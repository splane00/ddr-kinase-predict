#!/usr/bin/env python3
"""
Train gated-attention ABMIL (Ilse et al. 2018) on WSI feature bags with k-fold cross-validation.

Reads bags.csv from 03_normalize.py (slide_id, patient, TumorType, n_tiles, bag_path,
<targets...>, fold) and trains one model per fold:  test = fold k, validation = fold k+1,
train = the rest. Folds are patient-level, so no patient is in more than one split.

Tasks
  regression      (default) predict one or more continuous targets, e.g. the RPPA kinase pathway
                  scores (PI3K_AKT, RAS_MAPK, RTK, TSC_mTOR, ...). Targets are z-scored with train-fold
                  statistics; missing values are masked out of the loss.
  classification  predict a categorical column (default TumorType) with class-weighted cross-entropy.

Bags
  --bag-level patient (default) concatenates the tiles of all a patient's slides into one bag, since
  the RPPA targets are per patient. --bag-level slide trains per slide and averages predictions per
  patient for evaluation.

Pan-cancer caveat
  Pathway scores differ strongly between cancer types, so a model can score well just by recognising
  the tissue. For regression the report therefore also gives (a) a baseline that predicts each test
  patient's train-set cancer-type mean, and (b) the within-type Spearman correlation (predictions and
  truth centred per cancer type). Beat the baseline / show within-type signal before claiming more.

Metrics (06_metrics.py)
  every epoch     train/val loss, lr, gradient norm, attention entropy and the full validation metric set
                  (regression: spearman, pearson, r2, mae, rmse, within-type spearman, baseline deltas;
                  classification: accuracy, balanced accuracy, macro/weighted F1 and AUC, Brier, log loss, ECE)
  test (per fold) the same set; pooled out-of-fold with bootstrap 95% CIs, correlation p-values,
                  Benjamini-Hochberg q-values, per-cancer-type metrics, per-class tables, confusion matrix,
                  calibration bins

TensorBoard
  tensorboard --logdir <outdir>/tensorboard   (one run per fold + 'cv' with pooled results)
  scalars per epoch, test scatter plots / confusion matrix, attention histograms, hparams table

Run folders and checkpoints
  Each new run gets abmil_runs/MM-DD-YY_HH:MM (its start time; --runs-root changes the parent, --outdir
  names the folder yourself, e.g. one folder shared by Slurm array tasks). Per fold:
    best.pt   weights at the lowest validation loss (+ target scaling, settings): use for inference
    last.pt   everything needed to continue: weights, optimizer, scheduler, epoch, history, RNG state;
              rewritten after every epoch, so a killed job loses at most one epoch
  --resume <run folder> continues an interrupted run with its saved settings: finished folds are
  skipped, unfinished ones continue from last.pt. Re-using a run folder without --resume is refused.

Outputs (run folder)
  config.json, fold_<k>/{best.pt, last.pt, history.csv, test_predictions.csv, attention.h5 (optional)}
  cv_predictions.csv      out-of-fold predictions for every patient
  cv_metrics.csv          per fold x target;  cv_metrics_pooled.csv  pooled with CIs / p / q
  cv_metrics_by_type.csv  per cancer type;   cv_per_class.csv, cv_confusion.csv, cv_calibration.csv
  summary.txt
"""
import argparse
import importlib.util
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# 06_metrics.py starts with a digit, so it can't be imported by name: load it from this script's folder
_spec = importlib.util.spec_from_file_location("metrics", Path(__file__).resolve().parent / "06_metrics.py")
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:            # tensorboard not installed
    SummaryWriter = None

META = {"slide_id", "patient", "TumorType", "n_tiles", "bag_path", "fold"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bags", help="bags.csv from 03_normalize.py (required unless --resume)")
    p.add_argument("--runs-root", default="abmil_runs",
                   help="each new run gets its own folder here, named MM-DD-YY_HH:MM (start time)")
    p.add_argument("--outdir", help="explicit run folder instead of a timestamped one (e.g. shared by "
                                    "Slurm array tasks)")
    p.add_argument("--resume", metavar="RUN_DIR",
                   help="continue an interrupted run: unfinished folds restart from last.pt, finished "
                        "folds are kept; hyperparameters come from RUN_DIR/config.json")
    p.add_argument("--task", choices=["regression", "classification"], default="regression")
    p.add_argument("--targets", nargs="*", help="regression target columns (default: all non-meta columns)")
    p.add_argument("--label", default="TumorType", help="classification label column")
    p.add_argument("--bag-level", choices=["patient", "slide"], default="patient")
    p.add_argument("--folds", nargs="*", type=int, help="folds to run as test fold (default: all)")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--patience", type=int, default=10, help="early-stopping patience (epochs, on val loss)")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--accum", type=int, default=8, help="bags per optimiser step (gradient accumulation)")
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--attn-dim", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.25)
    p.add_argument("--max-train-tiles", type=int, default=8000,
                   help="random tile subsample per bag during training (augmentation + memory); 0 = all")
    p.add_argument("--tile-dropout", type=float, default=0.0, help="extra fraction of tiles dropped in training")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--target-mode", choices=["global", "residual"], default="global",
                   help="regression: 'global' z-scores targets with train-fold mean/SD; 'residual' subtracts the "
                        "train-fold cancer-type mean and scales by a shrunk type SD, so tissue type carries no "
                        "information about the training target. Predictions are reported in original units "
                        "(type mean added back), so judge by within_type_spearman / delta vs baseline.")
    p.add_argument("--sd-shrink", type=float, default=20.0,
                   help="residual mode: pseudo-count pulling each type's SD toward the pooled within-type SD "
                        "(0 = raw type SD; large = pooled SD for every type)")
    p.add_argument("--fold-scheme", choices=["file", "site"], default="file",
                   help="'file' = fold column in bags.csv; 'site' = reassign patient folds so each tissue source "
                        "site (TCGA-<site>-...) sits in exactly one fold, stratified by TumorType")
    p.add_argument("--n-folds", type=int, default=5, help="number of folds for --fold-scheme site")
    p.add_argument("--fold-seed", type=int, default=0, help="shuffle seed for --fold-scheme site")
    p.add_argument("--shuffle-within-type", action="store_true",
                   help="null control: permute regression targets among patients of the same TumorType before "
                        "training. within_type_spearman should fall to ~0; if not, something other than "
                        "within-type signal is driving it")
    p.add_argument("--save-attention", action="store_true", help="write test-set attention + coords per fold")
    p.add_argument("--tensorboard", default=None, help="TensorBoard log dir (default <outdir>/tensorboard)")
    p.add_argument("--no-tensorboard", action="store_true")
    p.add_argument("--n-boot", type=int, default=1000, help="bootstrap resamples for 95%% CIs (0 = off)")
    return p.parse_args()


# on --resume these come from the command line; everything else is restored from config.json
RUNTIME_ARGS = {"resume", "device", "workers", "folds", "n_boot", "no_tensorboard"}


def setup_run_dir(a):
    """Pick the run folder: --resume dir, explicit --outdir, or <runs-root>/MM-DD-YY_HH:MM."""
    if a.resume:
        run = Path(a.resume)
        cfg_p = run / "config.json"
        if not cfg_p.exists():
            sys.exit(f"--resume: {cfg_p} not found")
        cfg = json.loads(cfg_p.read_text())
        for key, v in cfg.items():
            if key in vars(a) and key not in RUNTIME_ARGS:
                setattr(a, key, v)
        a.outdir = str(run)
        return run
    if not a.bags:
        sys.exit("--bags is required for a new run")
    if a.outdir:
        return Path(a.outdir)
    stamp = time.strftime("%m-%d-%y_%H:%M")
    run, n = Path(a.runs_root) / stamp, 2
    while run.exists():                       # two runs started in the same minute
        run, n = Path(a.runs_root) / f"{stamp}_{n}", n + 1
    a.outdir = str(run)
    return run


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


# ---------------------------------------------------------------- data

def load_bag(path):
    path = Path(path)
    if path.suffix == ".pt":
        return torch.load(path, map_location="cpu", weights_only=True).float()
    import h5py
    with h5py.File(path) as f:
        return torch.from_numpy(f["features"][:]).float()


class BagDataset(Dataset):
    """One item per bag unit (patient or slide): concatenated features + target vector."""

    def __init__(self, units, y, train=False, max_tiles=0, tile_dropout=0.0):
        self.units, self.y = units, y          # units: list of (unit_id, [bag paths]); y: tensor
        self.train, self.max_tiles, self.tile_dropout = train, max_tiles, tile_dropout

    def __len__(self):
        return len(self.units)

    def __getitem__(self, i):
        uid, paths = self.units[i]
        x = torch.cat([load_bag(p) for p in paths])
        if self.train:
            n = x.shape[0]
            keep = n
            if self.tile_dropout:
                keep = max(1, int(n * (1 - self.tile_dropout * random.random())))
            if self.max_tiles:
                keep = min(keep, self.max_tiles)
            if keep < n:
                x = x[torch.randperm(n)[:keep]]
        return x, self.y[i], i


def collate_single(batch):
    return batch[0]


# ---------------------------------------------------------------- model

class GatedABMIL(nn.Module):
    def __init__(self, in_dim, n_out, hidden=512, attn_dim=256, dropout=0.25):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.attn_a = nn.Sequential(nn.Linear(hidden, attn_dim), nn.Tanh(), nn.Dropout(dropout))
        self.attn_b = nn.Sequential(nn.Linear(hidden, attn_dim), nn.Sigmoid(), nn.Dropout(dropout))
        self.attn_w = nn.Linear(attn_dim, 1)
        self.head = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(hidden // 2, n_out))

    def forward(self, x):                      # x: [n_tiles, in_dim]
        h = self.embed(x)
        a = self.attn_w(self.attn_a(h) * self.attn_b(h)).squeeze(-1)    # [n_tiles]
        a = torch.softmax(a, dim=0)
        z = a @ h                              # [hidden]
        return self.head(z), a


# ---------------------------------------------------------------- train / eval

def masked_mse(pred, y):
    m = ~torch.isnan(y)
    if not m.any():
        return pred.sum() * 0
    return F.mse_loss(pred[m], y[m])


def run_epoch(model, loader, a, opt=None, loss_fn=None, sched=None):
    train = opt is not None
    model.train(train)
    total, n, gnorms, ents = 0.0, 0, [], []
    outs = {}
    if train:
        opt.zero_grad(set_to_none=True)
    for step, (x, y, idx) in enumerate(loader, 1):
        x, y = x.to(a.device, non_blocking=True), y.to(a.device)
        with torch.set_grad_enabled(train), \
                torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.device.startswith("cuda")):
            out, att = model(x)
        out = out.float()
        loss = loss_fn(out.unsqueeze(0), y.unsqueeze(0))
        if train:
            (loss / a.accum).backward()
            if step % a.accum == 0 or step == len(loader):
                gnorms.append(float(nn.utils.clip_grad_norm_(model.parameters(), 1.0)))
                opt.step()
                if sched is not None:
                    sched.step()
                opt.zero_grad(set_to_none=True)
        total += loss.item()
        n += 1
        if not train:
            att = att.detach().float()
            # normalised attention entropy: 1 = uniform over tiles, -> 0 = focused on few tiles
            if att.numel() > 1:
                ents.append(float(-(att * att.clamp_min(1e-12).log()).sum() / math.log(att.numel())))
            outs[int(idx)] = (out.detach().cpu(), att.cpu())
    stats = dict(grad_norm=float(np.mean(gnorms)) if gnorms else np.nan,
                 attn_entropy=float(np.mean(ents)) if ents else np.nan)
    return total / max(n, 1), outs, stats


def build_units(df, level):
    key = "patient" if level == "patient" else "slide_id"
    g = df.groupby(key, sort=True)
    units = [(k, list(v["bag_path"])) for k, v in g]
    first = g.first()
    return units, first


def norm_stats(tr_units, target_cols, a):
    """Train-fold target normalisation. Returns mu(first), sd(first) -> DataFrames aligned with first's rows,
    plus a JSON-able dict for the checkpoint.
      global:   one mean / SD per target
      residual: per-TumorType mean; type SD shrunk toward the pooled within-type SD,
                sd_t^2 = ((n_t-1) s_t^2 + k s_pool^2) / (n_t-1+k). Types unseen in training fall back to global."""
    y = tr_units[target_cols]
    g_mu, g_sd = y.mean(), y.std().replace(0, 1)
    t_mu = t_sd = None
    if a.target_mode == "residual":
        grp = y.groupby(tr_units["TumorType"])
        t_mu, t_var, t_n = grp.mean(), grp.var(), grp.count()
        dof = (t_n - 1).clip(lower=0)
        pool_var = (t_var.fillna(0) * dof).sum() / dof.sum().replace(0, np.nan)
        k = a.sd_shrink
        t_sd = np.sqrt((t_var.fillna(0) * dof + k * pool_var) / (dof + k).replace(0, np.nan))
        t_sd = t_sd.fillna(g_sd).replace(0, 1)
        t_mu = t_mu.fillna(g_mu)

    def lookup(first, t, g):
        if t is None:
            return pd.DataFrame(np.tile(g.to_numpy(), (len(first), 1)), index=first.index, columns=target_cols)
        out = t.reindex(first["TumorType"].to_numpy())
        out.index = first.index
        return out.fillna(g)

    info = {"target_mode": a.target_mode, "target_mean": g_mu.to_dict(), "target_sd": g_sd.to_dict(),
            "type_mean": None if t_mu is None else t_mu.to_dict(),
            "type_sd": None if t_sd is None else t_sd.to_dict()}
    return (lambda first: lookup(first, t_mu, g_mu)), (lambda first: lookup(first, t_sd, g_sd)), info


def assign_site_folds(df, a, outdir):
    """Patient folds with every tissue source site (TCGA-<site>-...) in exactly one fold, stratified by
    TumorType (Howard et al. 2021, Nat Commun). Writes <run>/site_folds.csv."""
    from sklearn.model_selection import StratifiedGroupKFold
    pts = df.drop_duplicates("patient")[["patient", "TumorType"]].reset_index(drop=True)
    pts["site"] = pts["patient"].str.split("-").str[1]
    cv = StratifiedGroupKFold(n_splits=a.n_folds, shuffle=True, random_state=a.fold_seed)
    fold = np.full(len(pts), -1)
    for k, (_, te) in enumerate(cv.split(pts, pts["TumorType"], groups=pts["site"])):
        fold[te] = k
    pts["fold"] = fold
    assert (pts.groupby("site")["fold"].nunique() == 1).all()
    pts.to_csv(outdir / "site_folds.csv", index=False)
    tab = pd.crosstab(pts["TumorType"], pts["fold"])
    print(f"Site-preserved folds: {pts['site'].nunique()} sites -> {a.n_folds} folds "
          f"(seed {a.fold_seed}); patients per type x fold:")
    print(tab.to_string())
    if (tab == 0).any().any():
        print("  WARNING: a cancer type is missing from at least one fold; consider another --fold-seed")
    return df.drop(columns="fold", errors="ignore").merge(pts[["patient", "fold"]], on="patient", how="left")


def shuffle_within_type(df, target_cols, seed):
    """Null control: permute patient-level targets among patients of the same TumorType."""
    rng = np.random.default_rng(seed)
    pts = df.drop_duplicates("patient")[["patient", "TumorType", *target_cols]].reset_index(drop=True)
    for idx in pts.groupby("TumorType").indices.values():
        pts.loc[idx, target_cols] = pts.loc[rng.permutation(idx), target_cols].to_numpy()
    return df.drop(columns=target_cols).merge(pts[["patient", *target_cols]], on="patient", how="left")


def run_fold(k, df, folds, a, target_cols, classes, in_dim, outdir):
    fdir = outdir / f"fold_{k}"
    fdir.mkdir(parents=True, exist_ok=True)
    val_fold = folds[(folds.index(k) + 1) % len(folds)]
    parts = {"train": df[~df["fold"].isin([k, val_fold])], "val": df[df["fold"] == val_fold],
             "test": df[df["fold"] == k]}

    # targets
    if a.task == "regression":
        tr_units = parts["train"].groupby("patient")[[*target_cols, "TumorType"]].first()
        mu, sd, norm_info = norm_stats(tr_units, target_cols, a)
        to_y = lambda first: torch.tensor(((first[target_cols] - mu(first)) / sd(first)).to_numpy(np.float32))
        loss_fn = masked_mse
        n_out = len(target_cols)
    else:
        cidx = {c: i for i, c in enumerate(classes)}
        to_y = lambda first: torch.tensor(first[a.label].map(cidx).to_numpy(np.int64))
        counts = parts["train"].drop_duplicates("patient")[a.label].map(cidx).value_counts()
        w = torch.tensor([len(parts["train"].drop_duplicates("patient")) / (len(classes) * counts.get(i, 1))
                          for i in range(len(classes))], dtype=torch.float32, device=a.device)
        loss_fn = lambda o, y: F.cross_entropy(o, y, weight=w)
        n_out = len(classes)
        mu = sd = norm_info = None

    loaders, firsts = {}, {}
    for name, part in parts.items():
        units, first = build_units(part, a.bag_level)
        firsts[name] = first
        ds = BagDataset(units, to_y(first), train=name == "train",
                        max_tiles=a.max_train_tiles, tile_dropout=a.tile_dropout)
        loaders[name] = DataLoader(ds, batch_size=1, shuffle=name == "train", num_workers=a.workers,
                                   collate_fn=collate_single, pin_memory=a.device.startswith("cuda"),
                                   persistent_workers=a.workers > 0)
    print(f"\n=== fold {k}: train {len(loaders['train'].dataset)}, val {len(loaders['val'].dataset)} "
          f"(fold {val_fold}), test {len(loaders['test'].dataset)} {a.bag_level} bags")

    # cancer-type-mean baseline from the training fold (regression)
    base = None
    if a.task == "regression":
        tr_pts = parts["train"].drop_duplicates("patient")
        base = (tr_pts.groupby("TumorType")[target_cols].mean(), tr_pts[target_cols].mean())

    def frame(outs, first):
        raw = torch.stack([outs[i][0] for i in range(len(first))]).numpy()
        return pred_frame(raw, first, k, a, target_cols, classes, mu, sd, base)

    model = GatedABMIL(in_dim, n_out, a.hidden, a.attn_dim, a.dropout).to(a.device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    steps = a.epochs * math.ceil(len(loaders["train"]) / a.accum)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s / steps, 1))))
    meta = {"in_dim": in_dim, "n_out": n_out, "targets": target_cols, "classes": classes,
            **(norm_info or {}),
            "args": vars(a), "fold": k}

    best, best_ep, hist, start_ep, stopped = float("inf"), -1, [], 1, False
    last_p, best_p = fdir / "last.pt", fdir / "best.pt"
    if last_p.exists():                        # --resume: continue where the last checkpoint left off
        ck = torch.load(last_p, map_location=a.device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        best, best_ep, hist, stopped = ck["best_val_loss"], ck["best_epoch"], ck["history"], ck["stopped"]
        start_ep = ck["epoch"] + 1
        set_rng_state(ck["rng"])
        print(f"  resumed from epoch {ck['epoch']} (best epoch {best_ep}, val loss {best:.4f})"
              + ("; training had already finished" if stopped else ""))
    else:
        seed_all(a.seed + k)

    tb = make_writer(a, f"fold_{k}", purge_step=start_ep)   # drops TB points logged after the checkpoint
    for ep in range(start_ep, a.epochs + 1):
        if stopped:
            break
        t0 = time.time()
        tr_loss, _, tr_stats = run_epoch(model, loaders["train"], a, opt, loss_fn, sched)
        va_loss, va_outs, va_stats = run_epoch(model, loaders["val"], a, loss_fn=loss_fn)
        vm = M.fold_metrics(frame(va_outs, firsts["val"]), a.task, target_cols, classes, a.label)
        row = dict(epoch=ep, train_loss=tr_loss, val_loss=va_loss, lr=opt.param_groups[0]["lr"],
                   grad_norm=tr_stats["grad_norm"], val_attn_entropy=va_stats["attn_entropy"],
                   seconds=time.time() - t0)
        row |= flat_metrics(vm, "val")
        hist.append(row)
        if tb:
            for key, v in row.items():
                if key != "epoch" and v is not None and np.isfinite(v):
                    tb.add_scalar(tb_tag(key), v, ep)
        flag = ""
        if va_loss < best:
            best, best_ep, flag = va_loss, ep, " *"
            atomic_save({"model": model.state_dict(), "epoch": ep, "val_loss": va_loss, **meta}, best_p)
        stopped = ep - best_ep >= a.patience or ep == a.epochs
        atomic_save({"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                     "epoch": ep, "best_epoch": best_ep, "best_val_loss": best, "history": hist,
                     "stopped": stopped, "finished": False, "rng": get_rng_state(), **meta}, last_p)
        pd.DataFrame(hist).to_csv(fdir / "history.csv", index=False)
        key_metric = "val/mean_within_type_spearman" if a.task == "regression" else "val/balanced_accuracy"
        km = row.get(key_metric.replace("/", "_"), np.nan)
        print(f"  epoch {ep:3d}  train {tr_loss:.4f}  val {va_loss:.4f}  {key_metric.split('/')[1]} {km:.3f}  "
              f"({row['seconds']:.0f}s){flag}")
        if ep - best_ep >= a.patience:
            print(f"  early stop (best epoch {best_ep})")
    pd.DataFrame(hist).to_csv(fdir / "history.csv", index=False)

    model.load_state_dict(torch.load(best_p, map_location=a.device, weights_only=False)["model"])
    _, outs, te_stats = run_epoch(model, loaders["test"], a, loss_fn=loss_fn)
    pred = frame(outs, firsts["test"])
    pred.to_csv(fdir / "test_predictions.csv")

    if a.save_attention:
        save_attention(fdir / "attention.h5", loaders["test"].dataset.units, outs)

    if tb:
        tm = M.fold_metrics(pred, a.task, target_cols, classes, a.label)
        for key, v in (flat_metrics(tm, "test") | {"test_attn_entropy": te_stats["attn_entropy"],
                                                     "best_epoch": best_ep}).items():
            if v is not None and np.isfinite(v):
                tb.add_scalar(tb_tag(key), v, best_ep)
        atts = torch.cat([o[1] * len(o[1]) for o in outs.values()])   # x n_tiles: 1 = uniform weight
        tb.add_histogram("test/attention_relative_to_uniform", atts, best_ep)
        log_figures(tb, pred, a, target_cols, classes, best_ep)
        tb.close()

    ck = torch.load(last_p, map_location="cpu", weights_only=False)   # mark the fold complete
    ck["finished"] = True
    atomic_save(ck, last_p)
    return pred, best_ep


def atomic_save(obj, path):
    """Write to a temp file then rename, so a job killed mid-save never leaves a corrupt checkpoint."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def get_rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def set_rng_state(st):
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch"])
    if st.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


def fold_status(fdir):
    """'new', 'partial' (last.pt but not finished) or 'complete' (tested, predictions written)."""
    last = fdir / "last.pt"
    if not last.exists():
        return "complete" if (fdir / "test_predictions.csv").exists() else "new"
    ck = torch.load(last, map_location="cpu", weights_only=False)
    return "complete" if ck.get("finished") and (fdir / "test_predictions.csv").exists() else "partial"


def pred_frame(raw, first, k, a, target_cols, classes, mu, sd, base):
    """Model outputs -> prediction table in original target units (+ cancer-type baseline)."""
    pred = pd.DataFrame(index=first.index.rename("bag_id"))
    pred["patient"] = first["patient"] if "patient" in first else first.index
    pred["TumorType"] = first["TumorType"].to_numpy()
    pred["fold"] = k
    if a.task == "regression":
        tm, overall = base
        for j, c in enumerate(target_cols):
            pred[f"true_{c}"] = first[c].to_numpy()
            pred[f"pred_{c}"] = raw[:, j] * sd(first)[c].to_numpy() + mu(first)[c].to_numpy()
            pred[f"base_{c}"] = pred["TumorType"].map(tm[c]).fillna(overall[c]).to_numpy()
    else:
        prob = torch.softmax(torch.from_numpy(raw), 1).numpy()
        pred["true"] = first[a.label].to_numpy()
        pred["pred"] = [classes[i] for i in prob.argmax(1)]
        for j, c in enumerate(classes):
            pred[f"prob_{c}"] = prob[:, j]
    return pred


def flat_metrics(mdf, prefix):
    """fold_metrics table -> {prefix_target_metric: value}, plus means across regression targets."""
    out = {}
    regression = "spearman" in mdf.columns
    cols = [c for c in mdf.columns if c not in ("target", "n") and not c.endswith("_p")]
    for _, r in mdf.iterrows():
        for c in cols:
            out[f"{prefix}_{r['target']}_{c}" if regression else f"{prefix}_{c}"] = r[c]
    if regression:
        for c in ("spearman", "within_type_spearman", "r2", "delta_spearman_vs_baseline"):
            if c in mdf:
                out[f"{prefix}_mean_{c}"] = float(mdf[c].mean())
    return {k: (float(v) if v is not None else np.nan) for k, v in out.items()}


def tb_tag(key):
    """'val_PI3K_AKT_spearman' -> 'val/PI3K_AKT_spearman' (groups TensorBoard panels by split)."""
    head, _, rest = key.partition("_")
    if head in ("train", "val", "test") and rest:
        return f"{head}/{rest}"
    return f"train/{key}" if key in ("lr", "grad_norm", "seconds") else f"misc/{key}"


def make_writer(a, name, purge_step=None):
    if a.no_tensorboard:
        return None
    if SummaryWriter is None:
        if not getattr(make_writer, "warned", False):
            print("tensorboard not installed (pip install tensorboard): logging to CSV only")
            make_writer.warned = True
        return None
    return SummaryWriter(str(Path(a.tensorboard or Path(a.outdir) / "tensorboard") / name), purge_step=purge_step)


def log_figures(tb, pred, a, target_cols, classes, step):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    if a.task == "regression":
        types = sorted(pred["TumorType"].unique())
        cmap = plt.get_cmap("tab20", max(len(types), 1))
        for c in target_cols:
            fig, ax = plt.subplots(figsize=(5, 5))
            for i, t in enumerate(types):
                m = pred["TumorType"] == t
                ax.scatter(pred.loc[m, f"true_{c}"], pred.loc[m, f"pred_{c}"], s=10, alpha=0.7,
                           color=cmap(i), label=t)
            lim = np.nanpercentile(pred[[f"true_{c}", f"pred_{c}"]].to_numpy(), [1, 99])
            ax.plot(lim, lim, color="grey", lw=1, ls="--")
            ax.set_xlabel(f"true {c}")
            ax.set_ylabel(f"predicted {c}")
            ax.set_title(f"{c}: Spearman {M.spearman(pred[f'true_{c}'], pred[f'pred_{c}']):.3f}")
            if len(types) <= 20:
                ax.legend(fontsize=6, markerscale=1.5, ncol=2)
            fig.tight_layout()
            tb.add_figure(f"test/scatter_{c}", fig, step)
            plt.close(fig)
    else:
        cm = pd.crosstab(pd.Categorical(pred["true"], classes), pd.Categorical(pred["pred"], classes),
                         dropna=False).to_numpy()
        fig, ax = plt.subplots(figsize=(1 + 0.4 * len(classes), 1 + 0.4 * len(classes)))
        ax.imshow(cm / np.maximum(cm.sum(1, keepdims=True), 1), cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(classes)), classes, rotation=90, fontsize=7)
        ax.set_yticks(range(len(classes)), classes, fontsize=7)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        fig.tight_layout()
        tb.add_figure("test/confusion_matrix_row_normalised", fig, step)
        plt.close(fig)


def save_attention(path, units, outs):
    import h5py
    with h5py.File(path, "w") as f:
        for i, (uid, paths) in enumerate(units):
            att = outs[i][1].numpy()
            g = f.create_group(uid)
            g.create_dataset("attention", data=att)
            slides, coords = [], []
            for p in paths:
                h5 = Path(p).parent.parent / "h5_files" / (Path(p).stem + ".h5")
                n = None
                if h5.exists():
                    with h5py.File(h5) as hf:
                        c = hf["coords"][:]
                        coords.append(c)
                        n = len(c)
                slides += [Path(p).stem] * (n or 0)
            if coords and sum(len(c) for c in coords) == len(att):
                g.create_dataset("coords", data=np.concatenate(coords))
                g.create_dataset("slide_id", data=np.array(slides, dtype="S"))


def log_cv(a, tables, best_eps):
    """Pooled out-of-fold results + hyperparameters as a 'cv' TensorBoard run."""
    tb = make_writer(a, "cv")
    if tb is None:
        return
    pooled = tables["pooled"]
    regression = a.task == "regression"
    metrics = {}
    for _, r in pooled.iterrows():
        for c, v in r.items():
            if c in ("target",) or not isinstance(v, (int, float, np.floating, np.integer)) or not np.isfinite(v):
                continue
            key = f"cv/{r['target']}_{c}" if regression else f"cv/{c}"
            tb.add_scalar(key, float(v), 0)
            if not c.endswith(("_ci_low", "_ci_high", "_p", "_q")) and c != "n":
                metrics[key] = float(v)
    if regression:
        for c in ("spearman", "within_type_spearman", "delta_spearman_vs_baseline", "r2"):
            if c in pooled:
                metrics[f"cv/mean_{c}"] = float(pooled[c].mean())
    bt = tables.get("by_type")
    if regression and bt is not None and len(bt):
        for _, r in bt.iterrows():
            tb.add_scalar(f"cv_by_type/{r['target']}/{r['TumorType']}_spearman", float(r["spearman"]), 0)
    hp = {k: v for k, v in vars(a).items()
          if k in ("task", "bag_level", "lr", "weight_decay", "accum", "hidden", "attn_dim", "dropout",
                   "max_train_tiles", "tile_dropout", "epochs", "patience", "seed")}
    hp["mean_best_epoch"] = float(np.mean([v for v in best_eps.values() if v is not None] or [np.nan]))
    tb.add_hparams(hp, metrics, run_name=".")
    tb.close()


def main():
    a = parse_args()
    outdir = setup_run_dir(a)
    outdir.mkdir(parents=True, exist_ok=True)
    print(f"Run folder: {outdir.resolve()}" + ("  (resuming)" if a.resume else ""))
    seed_all(a.seed)
    df = pd.read_csv(a.bags)
    base = Path(a.bags).resolve().parent
    df["bag_path"] = df["bag_path"].map(lambda p: str(p if Path(p).is_absolute() else base / p))
    if a.fold_scheme == "file" and ("fold" not in df or df["fold"].isna().any()):
        sys.exit("bags.csv needs a complete 'fold' column (from 03_normalize.py)")
    if a.fold_scheme == "site":
        df = assign_site_folds(df, a, outdir)
    df["fold"] = df["fold"].astype(int)
    span = df.drop_duplicates("patient").assign(site=lambda d: d["patient"].str.split("-").str[1]) \
        .groupby("site")["fold"].nunique()
    if (span > 1).any():
        print(f"WARNING: {(span > 1).sum()}/{len(span)} tissue source sites span several folds, so site / batch "
              "effects can leak into the test fold. Use --fold-scheme site or site-preserving folds from "
              "03_normalize.py.")

    classes, target_cols = None, []
    if a.task == "regression":
        target_cols = a.targets or [c for c in df.columns if c not in META]
        if not target_cols:
            sys.exit("no regression targets: pass --targets or run 03_normalize.py with --targets")
        before = df["patient"].nunique()
        df = df[df[target_cols].notna().any(axis=1)]
        print(f"Regression targets: {', '.join(target_cols)}  ({before - df['patient'].nunique()} patients "
              f"dropped for having no target)")
    else:
        df = df[df[a.label].notna()]
        classes = sorted(df[a.label].astype(str).unique())
        df[a.label] = df[a.label].astype(str)
        print(f"Classification on {a.label}: {len(classes)} classes")

    if a.shuffle_within_type:
        if a.task != "regression":
            sys.exit("--shuffle-within-type needs --task regression")
        df = shuffle_within_type(df, target_cols, a.seed + 1000)
        print("NULL CONTROL: targets permuted within TumorType (expect within_type_spearman ~ 0)")
    in_dim = load_bag(df["bag_path"].iloc[0]).shape[1]
    folds = sorted(int(f) for f in df["fold"].unique())
    if len(folds) < 3:
        sys.exit("need >= 3 folds (train / val / test)")
    run = a.folds if a.folds else folds
    print(f"{df['patient'].nunique()} patients, {len(df)} slides, feature dim {in_dim}, "
          f"folds {folds}, device {a.device}")
    status = {k: fold_status(outdir / f"fold_{k}") for k in run}
    if not a.resume:
        started = [k for k, st in status.items() if st != "new"]
        if started:
            sys.exit(f"{outdir} already has checkpoints for fold(s) {started}. Continue with "
                     f"--resume {outdir}, or start a new run folder.")
    if not (outdir / "config.json").exists():     # array tasks sharing --outdir: the first one writes it
        (outdir / "config.json").write_text(json.dumps({**vars(a), "in_dim": in_dim, "targets": target_cols,
                                                        "classes": classes}, indent=2))
    if not a.no_tensorboard and SummaryWriter is not None:
        print(f"TensorBoard: tensorboard --logdir {Path(a.tensorboard or outdir / 'tensorboard').resolve()}")

    for k in run:
        if status[k] == "complete":
            print(f"\n=== fold {k}: already complete, skipping")
            continue
        run_fold(k, df, folds, a, target_cols, classes, in_dim, outdir)

    # pool every finished fold in the run folder (also those finished by other array tasks / earlier jobs)
    best_eps = {}
    for k in folds:
        fdir = outdir / f"fold_{k}"
        if fold_status(fdir) == "complete":
            best_eps[k] = torch.load(fdir / "last.pt", map_location="cpu", weights_only=False)["best_epoch"] \
                if (fdir / "last.pt").exists() else None
    missing = [k for k in folds if k not in best_eps]
    if missing:
        print(f"\nFolds {missing} not finished yet: metrics below cover {len(best_eps)}/{len(folds)} folds. "
              f"When they finish, re-score with: python3 06_metrics.py --run {outdir}  "
              f"(it re-pools every fold_*/test_predictions.csv)")
    preds, _ = M.pool_predictions(outdir, a.bag_level, a.task, classes, folds=sorted(best_eps))
    preds.to_csv(outdir / "cv_predictions.csv")
    print(f"\nComputing metrics ({a.n_boot} bootstrap resamples)...")
    tables = M.evaluate_run(preds, a.task, target_cols, classes, a.label, a.n_boot, a.seed)
    M.write_tables(tables, outdir)
    log_cv(a, tables, best_eps)

    lines = ["=" * 72, f"ABMIL {a.task} | {a.bag_level}-level bags | folds pooled: {sorted(best_eps)}"
             + (f" (missing {missing})" if missing else ""),
             f"best epochs: {best_eps}", f"target mode: {a.target_mode} | fold scheme: {a.fold_scheme}" + (" | NULL CONTROL: targets shuffled within type" if a.shuffle_within_type else ""), "=" * 72] + M.summary_lines(tables, a.task)
    txt = "\n".join(lines)
    print("\n" + txt)
    (outdir / "summary.txt").write_text(txt + "\n")


if __name__ == "__main__":
    main()
