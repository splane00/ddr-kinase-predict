#!/usr/bin/env python3
"""
07_aim2_explain.py - Specific Aim 2: which spatial / morphological features drive the
DDR (DNA_damage) predictions of the ABMIL model trained by 05_train.py?

Hypothesis: predictions come from biology (nuclear pleomorphism, chromatin, TILs),
not slide artifacts. Success criteria:
  (1) >=1 pre-specified nuclear feature differs between high- and low-attention tiles
      (paired Wilcoxon across patients, Benjamini-Hochberg q < 0.05);
  (2) attention rankings agree with Integrated Gradients (IG; Sundararajan et al., 2017)
      on held-out slides (median Spearman > 0 and top-K overlap > chance, one-sided p < 0.05).

Everything is computed on HELD-OUT data only: each patient is explained by the fold model
for which it was in the test set (fold_k/attention.h5 + fold_k/best.pt).

Stages (run in order; each reads earlier outputs from --out, default <run>/aim2):
  select    rank tiles by attention per slide, pick top-K / bottom-K, compute IG tile
            attributions for --target, attention-vs-IG agreement           [GPU helps]
  heatmaps  attention + IG heatmaps over slide thumbnails                  [CPU]
  tiles     write selected tiles as PNG at --tile-mpp (0.25 um/px = 40x,
            HoVer-Net PanNuke resolution)                                   [CPU]
  hovernet  run HoVer-Net (vqdang/hover_net, PanNuke "fast" type model, tile mode)
                                                                            [GPU, HoVer-Net env]
  features  per-tile nuclear morphometry, chromatin texture, lymphocyte density,
            and artifact metrics (blur, pen, folds, background)            [CPU]
  stats     paired high- vs low-attention tests + BH-FDR, pathomic clustering,
            IG agreement summary, success check, figures                   [CPU]
  all       select -> heatmaps -> tiles -> hovernet -> features -> stats

Example:
  python 07_aim2_explain.py --run abmil_runs/11-2-26 --stage select --device cuda
  python 07_aim2_explain.py --run abmil_runs/11-2-26 --stage tiles --workers 8
  python 07_aim2_explain.py --run abmil_runs/11-2-26 --stage hovernet \
      --hovernet-dir ~/hover_net --hovernet-ckpt ~/hover_net/hovernet_fast_pannuke_type_tf2pytorch.tar \
      --hovernet-python ~/miniconda3/envs/hovernet/bin/python
  python 07_aim2_explain.py --run abmil_runs/11-2-26 --stage features --workers 8
  python 07_aim2_explain.py --run abmil_runs/11-2-26 --stage stats

Notes / limitations (also written to summary.txt):
  * HoVer-Net PanNuke "inflammatory" class is used as the lymphocyte proxy (it also
    contains plasma cells / neutrophils).
  * HoVer-Net does not detect mitotic figures; aberrant mitoses need a dedicated
    mitosis detector and are not quantified here.
  * Attention in 05_train.py is a softmax over all tiles of a PATIENT (bag_level=patient);
    tiles are ranked within each slide.
"""
import argparse
import json
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import os
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")  # weka: no flock
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PANNUKE = {0: "nolabel", 1: "neoplastic", 2: "inflammatory", 3: "connective", 4: "dead", 5: "epithelial"}

# pre-specified test families (BH-FDR applied within each family)
PRIMARY = [  # nuclear biology: pleomorphism, shape, chromatin, TILs
    "tumor_nuc_area_median_um2", "tumor_nuc_area_cv", "tumor_nuc_circularity_median",
    "tumor_nuc_solidity_median", "tumor_nuc_eccentricity_median",
    "tumor_chromatin_H_mean", "tumor_chromatin_H_sd", "tumor_chromatin_glcm_contrast",
    "tumor_chromatin_glcm_homogeneity", "tumor_chromatin_entropy",
    "lymphocyte_density_mm2", "lymphocyte_fraction", "neoplastic_fraction", "nuclear_density_mm2",
]
ARTIFACT = ["tissue_frac", "white_frac", "blur_laplacian_var", "pen_frac", "dark_frac"]

# Macenko target identical to 03_normalize.py, so Aim 2 tiles are colour-normalised like the encoder input
REF_HE = np.array([[0.5626, 0.2159], [0.7201, 0.8012], [0.4062, 0.5581]])
REF_MAXC = np.array([1.9705, 1.0308])


def macenko_apply(rgb, he, maxc, ref_he=REF_HE, ref_maxc=REF_MAXC, io=240):
    shape = rgb.shape
    od = -np.log((rgb.reshape(-1, 3).astype(np.float32) + 1) / io)
    conc = np.linalg.lstsq(he, od.T, rcond=None)[0]
    conc *= (ref_maxc / maxc)[:, None]
    out = io * np.exp(-ref_he @ conc)
    return np.clip(out.T, 0, 255).astype(np.uint8).reshape(shape)


_QC = {}


def slide_stain(bag_path):
    """Per-slide Macenko fit stored by 03_normalize.py in <data>/slide_qc.tsv, or None (missing / failed fit)."""
    qc_p = Path(bag_path).parent.parent / "slide_qc.tsv"
    if qc_p not in _QC:
        q = pd.read_csv(qc_p, sep="\t", dtype=str) if qc_p.exists() else None
        _QC[qc_p] = None if q is None else q.drop_duplicates("slide_id", keep="last").set_index("slide_id")
    q, sid = _QC[qc_p], Path(bag_path).stem
    if q is None or "stain_H" not in q or sid not in q.index or pd.isna(q.at[sid, "stain_H"]):
        return None
    he = np.array([json.loads(q.at[sid, "stain_H"]), json.loads(q.at[sid, "stain_E"])]).T
    return he, np.array(json.loads(q.at[sid, "maxC"]))


# ----------------------------------------------------------------------------- model / data

def _gated_abmil():
    import torch.nn as nn
    import torch

    class GatedABMIL(nn.Module):  # identical to 05_train.py so best.pt loads strictly
        def __init__(self, in_dim, n_out, hidden=512, attn_dim=256, dropout=0.25):
            super().__init__()
            self.embed = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout))
            self.attn_a = nn.Sequential(nn.Linear(hidden, attn_dim), nn.Tanh(), nn.Dropout(dropout))
            self.attn_b = nn.Sequential(nn.Linear(hidden, attn_dim), nn.Sigmoid(), nn.Dropout(dropout))
            self.attn_w = nn.Linear(attn_dim, 1)
            self.head = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(dropout),
                                      nn.Linear(hidden // 2, n_out))

        def forward(self, x):
            h = self.embed(x)
            a = self.attn_w(self.attn_a(h) * self.attn_b(h)).squeeze(-1)
            a = torch.softmax(a, dim=0)
            return self.head(a @ h), a

    return GatedABMIL


def load_model(ckpt_path, device):
    import torch
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    args = ck.get("args", {}) or {}
    args = vars(args) if not isinstance(args, dict) else args
    m = _gated_abmil()(ck["in_dim"], ck["n_out"], args.get("hidden", 512),
                       args.get("attn_dim", 256), args.get("dropout", 0.25))
    m.load_state_dict(ck["model"])
    return m.eval().to(device), ck


def load_bag(path):
    import torch
    path = Path(path)
    if path.suffix == ".pt":
        return torch.load(path, map_location="cpu", weights_only=True).float()
    with h5py.File(path) as f:
        return torch.from_numpy(f["features"][:]).float()


def coords_h5(bag_path):
    """h5_files/<slide>.h5 next to the bag (same layout 03_normalize.py writes)."""
    p = Path(bag_path)
    return p if p.suffix == ".h5" else p.parent.parent / "h5_files" / (p.stem + ".h5")


def integrated_gradients(model, x, t, steps=32, baseline="zeros"):
    """IG of output t w.r.t. tile features; returns per-tile attribution (sum over feature dims)
    and the completeness gap (sum of attributions - [f(x) - f(x0)])."""
    import torch
    x0 = torch.zeros_like(x) if baseline == "zeros" else x.mean(0, keepdim=True).expand_as(x)
    grad_sum = torch.zeros_like(x)
    for s in range(steps):  # midpoint Riemann sum
        alpha = (s + 0.5) / steps
        xi = (x0 + alpha * (x - x0)).detach().requires_grad_(True)
        y = model(xi)[0][t]
        (g,) = torch.autograd.grad(y, xi)
        grad_sum += g
    attr = ((x - x0) * grad_sum / steps).sum(1)
    with torch.no_grad():
        delta = (model(x)[0][t] - model(x0)[0][t]).item()
    return attr.detach().cpu().numpy(), float(attr.sum().item() - delta), delta


def _pick(v, name, i):
    """target mean/sd may be saved as a Series/dict (by name), a list/array (by index) or a scalar."""
    if isinstance(v, (dict, pd.Series)):
        return float(v[name])
    if np.ndim(v):
        return float(np.asarray(v)[i])
    return float(v)


def spearman(a, b):
    from scipy.stats import spearmanr
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return float(spearmanr(a, b).correlation)


# ----------------------------------------------------------------------------- stage: select

def stage_select(a, cfg):
    import torch
    out = a.out / "select"
    (out / "tile_scores").mkdir(parents=True, exist_ok=True)
    bags = pd.read_csv(a.bags)
    path_of = dict(zip(bags["slide_id"].astype(str), bags["bag_path"]))
    type_of = {**dict(zip(bags["patient"].astype(str), bags["TumorType"])),
               **dict(zip(bags["slide_id"].astype(str), bags["TumorType"]))}
    fold_dirs = sorted(d for d in a.run.glob("fold_*") if (d / "attention.h5").exists() and (d / "best.pt").exists())
    if a.folds:
        fold_dirs = [d for d in fold_dirs if int(d.name.split("_")[1]) in a.folds]
    if not fold_dirs:
        sys.exit(f"no fold_*/attention.h5 + best.pt under {a.run} (train with --save-attention)")

    sel_rows, agr_rows = [], []
    for fd in fold_dirs:
        k = int(fd.name.split("_")[1])
        model, ck = load_model(fd / "best.pt", a.device)
        if a.target not in ck["targets"]:
            sys.exit(f"--target {a.target} not in model targets {ck['targets']}")
        t = ck["targets"].index(a.target)
        mu_g, sd_g = (_pick(ck.get(key, v), a.target, t) for key, v in (("target_mean", 0.0), ("target_sd", 1.0)))
        residual = ck.get("target_mode") == "residual" and bool(ck.get("type_mean"))
        with h5py.File(fd / "attention.h5") as f:
            uids = list(f.keys())
            print(f"fold {k}: {len(uids)} held-out patients", flush=True)
            for n_done, uid in enumerate(uids):
                g = f[uid]
                if "coords" not in g or "slide_id" not in g:
                    print(f"  {uid}: no coords in attention.h5, skipped")
                    continue
                att = g["attention"][:].astype(np.float64)
                coords = g["coords"][:]
                sids = np.array([s.decode() if isinstance(s, bytes) else str(s) for s in g["slide_id"][:]])
                order = list(dict.fromkeys(sids))
                if any(s not in path_of for s in order):
                    print(f"  {uid}: slide missing from {a.bags}, skipped")
                    continue
                x = torch.cat([load_bag(path_of[s]) for s in order]).to(a.device)
                if len(x) != len(att):
                    print(f"  {uid}: {len(x)} feature rows vs {len(att)} attention values, skipped")
                    continue
                # coords: prefer the (possibly repaired, see 07_fix_coords.py) h5_files over the copy in attention.h5
                hc = []
                for s in order:
                    h = coords_h5(path_of[s])
                    if h.exists():
                        with h5py.File(h, "r") as hf:
                            hc.append(hf["coords"][:])
                if len(hc) == len(order) and sum(map(len, hc)) == len(att):
                    coords = np.concatenate(hc)
                if any(np.abs(coords[sids == s]).max() == 0 for s in order):
                    print(f"  {uid}: all-zero tile coords for a slide (run 07_fix_coords.py), skipped")
                    continue
                with torch.no_grad():
                    pred, att_re = model(x)
                # relative difference: attention.h5 was written under bf16 autocast, this pass is fp32
                att_check = float(np.max(np.abs(att_re.cpu().numpy() - att)) / max(float(att.max()), 1e-12))
                ig, gap, delta = integrated_gradients(model, x, t, a.ig_steps, a.ig_baseline)
                np.savez_compressed(out / "tile_scores" / f"{uid}.npz", attention=att, ig=ig,
                                    coords=coords, slide_id=sids)
                n = len(att)
                kk = min(a.k, max(1, n // 5))
                top_att = set(np.argsort(-att)[:kk]); top_ig = set(np.argsort(-np.abs(ig))[:kk])
                mu, sd = mu_g, sd_g
                if residual:   # residual mode: model output is z relative to the patient's cancer-type mean / SD
                    tt = type_of.get(uid)
                    mu = ck["type_mean"].get(a.target, {}).get(tt, mu_g)
                    sd = ck["type_sd"].get(a.target, {}).get(tt, sd_g)
                agr_rows.append(dict(
                    patient=uid, fold=k, n_tiles=n, n_slides=len(order),
                    pred=float(pred[t]) * sd + mu, pred_z=float(pred[t]),
                    spearman_att_ig=spearman(att, ig), spearman_att_absig=spearman(att, np.abs(ig)),
                    topk=kk, topk_overlap=len(top_att & top_ig) / kk, topk_expected=kk / n,
                    ig_completeness_gap=gap, ig_delta=delta, attn_check_maxdiff=att_check))
                for s in order:
                    idx = np.where(sids == s)[0]
                    if len(idx) < a.min_tiles:
                        continue
                    r = np.argsort(np.argsort(att[idx]))  # 0 = lowest attention in slide
                    pct = r / max(1, len(idx) - 1)
                    srt = idx[np.argsort(-att[idx])]
                    for grp, pick in (("high", srt[:a.k]), ("low", srt[::-1][:a.k])):
                        for i in pick:
                            j = int(np.where(idx == i)[0][0])
                            sel_rows.append(dict(
                                patient=uid, slide_id=s, fold=k, group=grp, tile_idx=int(i),
                                x=int(coords[i][0]), y=int(coords[i][1]), attention=att[i],
                                attn_pct_in_slide=pct[j], ig=ig[i], n_tiles_slide=len(idx),
                                bag_path=path_of[s]))
                if (n_done + 1) % 25 == 0:
                    print(f"  {n_done + 1}/{len(uids)}", flush=True)
                if a.max_patients and n_done + 1 >= a.max_patients:
                    break
        del model
        if str(a.device).startswith("cuda"):
            torch.cuda.empty_cache()

    sel = pd.DataFrame(sel_rows); agr = pd.DataFrame(agr_rows)
    sel.to_csv(out / "tiles_selected.csv", index=False)
    agr.to_csv(out / "ig_agreement.csv", index=False)
    bad = (agr["attn_check_maxdiff"] > 0.05).sum() if len(agr) else 0
    print(f"select: {sel.slide_id.nunique() if len(sel) else 0} slides, {len(sel)} tiles selected; "
          f"{len(agr)} patients with IG. median Spearman(att,|IG|) = "
          f"{agr.spearman_att_absig.median() if len(agr) else float('nan'):.3f}")
    if bad:
        print(f"WARNING: recomputed attention differs from attention.h5 for {bad} patients "
              "(wrong --bags/features for this run?)")


# ----------------------------------------------------------------------------- stage: heatmaps

def stage_heatmaps(a, cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import openslide
    out = a.out / "heatmaps"; out.mkdir(parents=True, exist_ok=True)
    sel = pd.read_csv(a.out / "select" / "tiles_selected.csv")
    agr = pd.read_csv(a.out / "select" / "ig_agreement.csv")
    slides = find_slides(a.slide_dir)
    rng = np.random.default_rng(a.seed)
    pats = agr["patient"].tolist()
    pats = list(rng.choice(pats, min(a.n_heatmaps, len(pats)), replace=False)) if a.n_heatmaps else pats
    for uid in pats:
        z = np.load(a.out / "select" / "tile_scores" / f"{uid}.npz", allow_pickle=False)
        att, ig, coords, sids = z["attention"], z["ig"], z["coords"], z["slide_id"].astype(str)
        for s in dict.fromkeys(sids):
            fn = s + ".svs"
            if fn not in slides:
                continue
            idx = np.where(sids == s)[0]
            bag_path = sel.loc[sel.slide_id == s, "bag_path"]
            ps0 = patch_level0(bag_path.iloc[0]) if len(bag_path) else None
            if ps0 is None:
                continue
            sl = openslide.OpenSlide(str(slides[fn]))
            thumb = sl.get_thumbnail((2048, 2048)).convert("RGB")
            ds = sl.dimensions[0] / thumb.size[0]
            sl.close()
            W, H = thumb.size
            amap = np.full((H, W), np.nan); imap = np.full((H, W), np.nan)
            ar = np.argsort(np.argsort(att[idx])) / max(1, len(idx) - 1)
            ig_s = ig[idx]; lim = np.nanpercentile(np.abs(ig_s), 99) or 1.0
            step = max(1, int(round(ps0 / ds)))
            for v1, v2, (cx, cy) in zip(ar, np.clip(ig_s / lim, -1, 1), coords[idx]):
                x0, y0 = int(cx / ds), int(cy / ds)
                amap[y0:y0 + step, x0:x0 + step] = v1
                imap[y0:y0 + step, x0:x0 + step] = v2
            fig, ax = plt.subplots(1, 3, figsize=(18, 6.5))
            for axi in ax:
                axi.imshow(thumb); axi.axis("off")
            ax[1].imshow(amap, cmap="inferno", alpha=0.6, vmin=0, vmax=1)
            ax[2].imshow(imap, cmap="coolwarm", alpha=0.6, vmin=-1, vmax=1)
            ss = sel[(sel.slide_id == s)]
            for grp, col in (("high", "lime"), ("low", "cyan")):
                for _, r in ss[ss.group == grp].iterrows():
                    ax[1].add_patch(plt.Rectangle((r.x / ds, r.y / ds), step, step, fill=False, ec=col, lw=1))
            ax[0].set_title(s[:23]); ax[1].set_title("attention (rank in slide); green=top-K, cyan=bottom-K")
            ax[2].set_title(f"Integrated Gradients for {a.target} (red = raises prediction)")
            fig.tight_layout(); fig.savefig(out / f"{s}.png", dpi=110); plt.close(fig)
    print(f"heatmaps -> {out}")


def find_slides(slide_dir):
    found = {}
    for p in Path(slide_dir).rglob("*.svs"):
        found.setdefault(p.name, p)
    return found


def patch_level0(bag_path):
    h = coords_h5(bag_path)
    if not h.exists():
        return None
    with h5py.File(h) as f:
        at = f["coords"].attrs
        return float(at["patch_size_level0"]) if "patch_size_level0" in at else None


# ----------------------------------------------------------------------------- stage: tiles

def _read_tile(slide, xy, step0, out_px):
    from PIL import Image
    level = slide.get_best_level_for_downsample(step0 / out_px)
    size = int(round(step0 / slide.level_downsamples[level]))
    img = slide.read_region((int(xy[0]), int(xy[1])), level, (size, size))
    bg = Image.new("RGB", img.size, (255, 255, 255)); bg.paste(img, mask=img.split()[3])
    return bg.resize((out_px, out_px), Image.LANCZOS) if size != out_px else bg


def refit_stain(slide, target_mpp, patch, thresh=0.5, fit_tiles=64, seed=0):
    """Re-derive the slide's Macenko fit exactly as 03_normalize.py did (deterministic tiling + seeded tile
    pick, same defaults), for slides whose slide_qc.tsv row lost its stain columns. None if it fails."""
    import importlib.util
    try:
        spec = importlib.util.spec_from_file_location("n03", Path(__file__).resolve().parent / "03_normalize.py")
        n03 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(n03)
        mpp0, _ = n03.slide_mpp(slide)
        mask, ds, _ = n03.tissue_mask(slide)
        coords, fracs, step0 = n03.tile_grid(slide, mask, ds, mpp0, target_mpp, patch, thresh)
        rng = np.random.default_rng(seed)
        cand = np.argsort(-fracs)[: max(fit_tiles * 4, fit_tiles)]
        pick = rng.choice(cand, min(fit_tiles, len(cand)), replace=False)
        return n03.macenko_fit(np.stack([n03.read_tile(slide, coords[i], step0, patch) for i in pick]))
    except Exception:                                   # noqa: BLE001
        return None


def _tiles_worker(job):
    import openslide
    from PIL import Image
    svs, rows, out_px, png_dir, stain, tmpp, ps = job
    sl = openslide.OpenSlide(str(svs)); done = []
    src = "slide_qc" if stain is not None else "refit"
    if stain is None and not all((png_dir / f"{r['slide_id']}__{r['x']}_{r['y']}.png").exists() for r in rows):
        stain = refit_stain(sl, tmpp, ps)
    if stain is None:
        src = "none"
    for r in rows:
        p = png_dir / f"{r['slide_id']}__{r['x']}_{r['y']}.png"
        if not p.exists():
            img = _read_tile(sl, (r["x"], r["y"]), r["ps0"], out_px)
            if stain is not None:
                img = Image.fromarray(macenko_apply(np.asarray(img), *stain))
            img.save(p)
        done.append(p.name)
    sl.close()
    return done, src


def stage_tiles(a, cfg):
    png_dir = a.out / "tiles" / "png"; png_dir.mkdir(parents=True, exist_ok=True)
    sel = pd.read_csv(a.out / "select" / "tiles_selected.csv")
    slides = find_slides(a.slide_dir)
    jobs, ps0_cache = [], {}
    for s, g in sel.groupby("slide_id"):
        if s + ".svs" not in slides:
            print(f"  {s}: .svs not found under {a.slide_dir}"); continue
        bp = g.bag_path.iloc[0]
        if bp not in ps0_cache:
            ps0_cache[bp] = patch_level0(bp)
        if ps0_cache[bp] is None:
            print(f"  {s}: no patch_size_level0 in coords attrs"); continue
        h = coords_h5(bp)
        with h5py.File(h) as f:
            tmpp = float(f["coords"].attrs.get("target_mpp", 0.5)); ps = int(f["coords"].attrs.get("patch_size", 256))
        out_px = int(round(ps * tmpp / a.tile_mpp))
        rows = [dict(slide_id=s, x=int(r.x), y=int(r.y), ps0=ps0_cache[bp]) for r in g.itertuples()]
        jobs.append((slides[s + ".svs"], rows, out_px, png_dir, slide_stain(bp), tmpp, ps))
    with Pool(a.workers) as pool:
        srcs = {}
        for i, (_, src) in enumerate(pool.imap_unordered(_tiles_worker, jobs), 1):
            srcs[src] = srcs.get(src, 0) + 1
            if i % 50 == 0:
                print(f"  {i}/{len(jobs)} slides", flush=True)
    sel["tile_png"] = [f"{s}__{x}_{y}.png" for s, x, y in zip(sel.slide_id, sel.x, sel.y)]
    sel.to_csv(a.out / "tiles" / "tiles_selected.csv", index=False)
    print(f"  Macenko stain fit per slide (slide_qc = stored, refit = re-derived, none = left raw): {srcs}")
    print(f"tiles: {len(list(png_dir.glob('*.png')))} PNGs at {a.tile_mpp} um/px -> {png_dir}")


# ----------------------------------------------------------------------------- stage: hovernet

def stage_hovernet(a, cfg):
    if not a.hovernet_dir or not a.hovernet_ckpt:
        sys.exit("--hovernet-dir and --hovernet-ckpt are required (git clone https://github.com/vqdang/hover_net; "
                 "PanNuke checkpoint: hovernet_fast_pannuke_type_tf2pytorch.tar)")
    hd = Path(a.hovernet_dir).expanduser()
    inp = a.out / "tiles" / "png"; outd = a.out / "hovernet"; outd.mkdir(parents=True, exist_ok=True)
    cmd = [a.hovernet_python, str(hd / "run_infer.py"), f"--gpu={a.hovernet_gpu}", "--nr_types=6",
           f"--type_info_path={hd / 'type_info.json'}", "--model_mode=fast",
           f"--model_path={Path(a.hovernet_ckpt).expanduser()}", f"--batch_size={a.hovernet_batch}",
           f"--nr_inference_workers={a.workers}", f"--nr_post_proc_workers={a.workers}",
           "tile", f"--input_dir={inp}", f"--output_dir={outd}", "--mem_usage=0.01"]
    print(" ".join(cmd), flush=True)
    import os  # HoVer-Net env must not see ~/.local user-site packages (other torch/numpy versions)
    subprocess.run(cmd, check=True, cwd=hd, env={**os.environ, "PYTHONNOUSERSITE": "1"})
    print(f"hovernet: {len(list((outd / 'json').glob('*.json')))} json -> {outd / 'json'}")


# ----------------------------------------------------------------------------- stage: features

def _nucleus_feats(H, gray, nuc, mpp):
    from skimage.draw import polygon
    from skimage.measure import regionprops
    from skimage.feature import graycomatrix, graycoprops
    cont = np.asarray(nuc["contour"])
    if len(cont) < 5:
        return None
    x0, y0 = cont.min(0); x1, y1 = cont.max(0) + 1
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None
    m = np.zeros((y1 - y0, x1 - x0), bool)
    rr, cc = polygon(cont[:, 1] - y0, cont[:, 0] - x0, m.shape); m[rr, cc] = True
    if m.sum() < 10:
        return None
    rp = regionprops(m.astype(np.uint8))[0]
    area, per = rp.area * mpp ** 2, rp.perimeter * mpp
    h = H[y0:y1, x0:x1][m]
    patch = gray[y0:y1, x0:x1]
    q = np.where(m, 1 + np.clip(patch / 256 * 31, 0, 30).astype(np.uint8), 0)  # 0 = outside nucleus
    glcm = graycomatrix(q, [1], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=32)
    glcm[0, :] = 0; glcm[:, 0] = 0
    glcm = glcm.astype(float); s = glcm.sum((0, 1), keepdims=True); glcm = np.divide(glcm, s, out=np.zeros_like(glcm), where=s > 0)
    hist = np.histogram(h, bins=16, range=(0, max(h.max(), 1e-6)))[0].astype(float); hist /= hist.sum()
    return dict(type=int(nuc.get("type") or 0), area=area,
                circularity=4 * np.pi * rp.area / max(rp.perimeter, 1e-6) ** 2,
                solidity=rp.solidity, eccentricity=rp.eccentricity, perimeter=per,
                H_mean=float(h.mean()), H_sd=float(h.std()),
                glcm_contrast=float(graycoprops(glcm, "contrast").mean()),
                glcm_homogeneity=float(graycoprops(glcm, "homogeneity").mean()),
                entropy=float(-(hist[hist > 0] * np.log2(hist[hist > 0])).sum()))


def _artifact_feats(rgb):
    from skimage.color import rgb2hsv, rgb2gray
    from scipy.ndimage import laplace
    hsv = rgb2hsv(rgb); g = rgb2gray(rgb)
    white = (g > 0.86) & (hsv[..., 1] < 0.1)
    pen = (hsv[..., 1] > 0.35) & (((hsv[..., 0] > 0.15) & (hsv[..., 0] < 0.55)) | ((hsv[..., 0] > 0.55) & (hsv[..., 0] < 0.72) & (hsv[..., 2] < 0.6)))
    dark = g < 0.25  # tissue folds / thick areas / debris
    return dict(tissue_frac=float(1 - white.mean()), white_frac=float(white.mean()),
                blur_laplacian_var=float(laplace(g).var()), pen_frac=float(pen.mean()), dark_frac=float(dark.mean()))


def _features_worker(job):
    from PIL import Image
    from skimage.color import rgb2hed
    png, js, mpp, min_nuc = job
    rgb = np.asarray(Image.open(png).convert("RGB"))
    row = dict(tile_png=png.name, **_artifact_feats(rgb))
    H = rgb2hed(rgb)[..., 0]
    gray = (255 - rgb.mean(2))  # darker = denser chromatin
    nucs = json.loads(js.read_text()).get("nuc", {}) if js.exists() else {}
    feats = [f for f in (_nucleus_feats(H, gray, n, mpp) for n in nucs.values()) if f]
    nf = pd.DataFrame(feats)
    tissue_mm2 = rgb.shape[0] * rgb.shape[1] * (mpp / 1000) ** 2 * max(row["tissue_frac"], 1e-3)
    n_all = len(nf)
    row.update(n_nuclei=n_all, nuclear_density_mm2=n_all / tissue_mm2, hovernet_json=js.exists())
    if n_all:
        n_inf = int((nf.type == 2).sum()); n_neo = int((nf.type == 1).sum())
        row.update(n_inflammatory=n_inf, n_neoplastic=n_neo, lymphocyte_density_mm2=n_inf / tissue_mm2,
                   lymphocyte_fraction=n_inf / n_all, neoplastic_fraction=n_neo / n_all)
        tum = nf[nf.type == 1]
        if len(tum) >= min_nuc:
            row.update(tumor_nuc_area_median_um2=tum.area.median(),
                       tumor_nuc_area_cv=tum.area.std() / tum.area.mean(),
                       tumor_nuc_circularity_median=tum.circularity.median(),
                       tumor_nuc_solidity_median=tum.solidity.median(),
                       tumor_nuc_eccentricity_median=tum.eccentricity.median(),
                       tumor_chromatin_H_mean=tum.H_mean.median(), tumor_chromatin_H_sd=tum.H_sd.median(),
                       tumor_chromatin_glcm_contrast=tum.glcm_contrast.median(),
                       tumor_chromatin_glcm_homogeneity=tum.glcm_homogeneity.median(),
                       tumor_chromatin_entropy=tum.entropy.median())
    return row


def stage_features(a, cfg):
    sel = pd.read_csv(a.out / "tiles" / "tiles_selected.csv")
    png_dir = a.out / "tiles" / "png"; jdir = a.out / "hovernet" / "json"
    jobs = [(png_dir / p, jdir / (Path(p).stem + ".json"), a.tile_mpp, a.min_nuclei)
            for p in sel.tile_png.unique() if (png_dir / p).exists()]
    if not any(j[1].exists() for j in jobs):
        sys.exit(f"no HoVer-Net json in {jdir}: run --stage hovernet first")
    with Pool(a.workers) as pool:
        rows = []
        for i, r in enumerate(pool.imap_unordered(_features_worker, jobs, chunksize=8), 1):
            rows.append(r)
            if i % 1000 == 0:
                print(f"  {i}/{len(jobs)} tiles", flush=True)
    feats = pd.DataFrame(rows)
    df = sel.merge(feats, on="tile_png", how="inner")
    out = a.out / "features"; out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "tile_features.csv", index=False)
    miss = (~df.hovernet_json).sum()
    print(f"features: {len(df)} tiles -> {out / 'tile_features.csv'}" + (f" ({miss} without HoVer-Net json)" if miss else ""))


# ----------------------------------------------------------------------------- stage: stats

def bh(p):
    p = np.asarray(p, float); q = np.full_like(p, np.nan); ok = ~np.isnan(p)
    if ok.sum():
        pv = p[ok]; n = len(pv); o = np.argsort(pv)
        qq = np.minimum.accumulate((pv[o] * n / np.arange(1, n + 1))[::-1])[::-1]
        q[np.where(ok)[0][o]] = np.minimum(qq, 1)
    return q


def paired_tests(df, feats, family):
    """Per patient: mean over slides of (median feature in high tiles - median in low tiles).
    Two-sided Wilcoxon signed-rank across patients (patients are the independent unit)."""
    from scipy.stats import wilcoxon
    rows = []
    for f in feats:
        if f not in df:
            continue
        s = df.groupby(["patient", "slide_id", "group"])[f].median().unstack("group")
        if not {"high", "low"} <= set(s.columns):
            continue
        s = s.dropna(subset=["high", "low"])
        pdiff = (s["high"] - s["low"]).groupby(level="patient").mean()
        hi = s["high"].groupby(level="patient").mean(); lo = s["low"].groupby(level="patient").mean()
        sdv = df[f].std()
        r = dict(family=family, feature=f, n_patients=len(pdiff), median_high=hi.median(), median_low=lo.median(),
                 median_diff=pdiff.median(), std_diff=pdiff.mean() / sdv if sdv else np.nan,
                 frac_patients_high_gt_low=float((pdiff > 0).mean()) if len(pdiff) else np.nan, p=np.nan,
                 rank_biserial=np.nan)
        d = pdiff[pdiff != 0]
        if len(d) >= 6:
            res = wilcoxon(d)
            rk = pd.Series(np.abs(d)).rank().to_numpy()
            wp, wm = rk[d.to_numpy() > 0].sum(), rk[d.to_numpy() < 0].sum()
            r.update(p=float(res.pvalue), rank_biserial=(wp - wm) / (wp + wm))
        rows.append(r)
    res = pd.DataFrame(rows)
    if len(res):
        res["q_bh"] = bh(res["p"])
    return res


def cluster_enrichment(df):
    """Per patient: share of its high-attention tiles in cluster c minus share of its low-attention tiles in c.
    Two-sided Wilcoxon across patients (patients, not tiles, are the independent unit); BH across clusters."""
    from scipy.stats import wilcoxon
    cnt = df.groupby(["patient", "group", "pathomic_cluster"]).size().unstack("pathomic_cluster", fill_value=0)
    share = cnt.div(cnt.sum(axis=1), axis=0)
    groups = set(share.index.get_level_values("group"))
    if not {"high", "low"} <= groups:
        return pd.DataFrame(columns=["cluster", "n_patients", "median_diff", "mean_diff", "p", "q_bh"])
    diff = (share.xs("high", level="group") - share.xs("low", level="group")).dropna()
    rows = []
    for c in diff.columns:
        d = diff[c][diff[c] != 0]
        rows.append(dict(cluster=c, n_patients=len(diff), median_diff=float(diff[c].median()),
                         mean_diff=float(diff[c].mean()),
                         p=float(wilcoxon(d).pvalue) if len(d) >= 6 else np.nan))
    res = pd.DataFrame(rows)
    res["q_bh"] = bh(res["p"])
    return res


def stage_stats(a, cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import wilcoxon, chi2_contingency
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    out = a.out / "stats"; out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(a.out / "features" / "tile_features.csv")
    agr = pd.read_csv(a.out / "select" / "ig_agreement.csv")
    lines = [f"Aim 2 summary  run={a.run}  target={a.target}  K={a.k} tiles/group/slide",
             f"{df.patient.nunique()} held-out patients, {df.slide_id.nunique()} slides, {len(df)} tiles", ""]

    # 1) high vs low attention
    prim = paired_tests(df, PRIMARY, "primary_nuclear"); art = paired_tests(df, ARTIFACT, "artifact")
    tests = pd.concat([prim, art], ignore_index=True)
    tests.to_csv(out / "high_vs_low_tests.csv", index=False)
    sig = prim[prim.q_bh < a.alpha] if len(prim) else prim
    lines.append(f"[1] high vs low attention: {len(sig)}/{len(prim)} primary features with BH q < {a.alpha}")
    for r in prim.sort_values("p").itertuples():
        lines.append(f"    {r.feature:36s} diff={r.median_diff:+.4g} (std {r.std_diff:+.2f}) "
                     f"rbc={r.rank_biserial:+.2f} n={r.n_patients} p={r.p:.2e} q={r.q_bh:.2e}")
    if len(art):
        sa = art[art.q_bh < a.alpha]
        lines.append(f"    artifact metrics with q < {a.alpha}: {', '.join(sa.feature) or 'none'}"
                     + ("  <- check: attention may track artifacts" if len(sa) else ""))
    crit1 = len(sig) > 0

    # 2) attention vs IG agreement (held-out)
    agr = agr.dropna(subset=["spearman_att_absig"])
    lines.append("")
    if len(agr) >= 6:
        p_rho = wilcoxon(agr.spearman_att_absig, alternative="greater").pvalue
        ov = agr.topk_overlap - agr.topk_expected
        p_ov = wilcoxon(ov[ov != 0], alternative="greater").pvalue if (ov != 0).sum() >= 6 else np.nan
        crit2 = (agr.spearman_att_absig.median() > 0) and p_rho < a.alpha and (p_ov < a.alpha)
        lines += [f"[2] attention vs |IG| on {len(agr)} held-out patients: median Spearman = "
                  f"{agr.spearman_att_absig.median():.3f} (IQR {agr.spearman_att_absig.quantile(.25):.3f}-"
                  f"{agr.spearman_att_absig.quantile(.75):.3f}), one-sided Wilcoxon p = {p_rho:.2e}",
                  f"    top-K overlap median {agr.topk_overlap.median():.3f} vs chance {agr.topk_expected.median():.4f}, p = {p_ov:.2e}",
                  f"    signed Spearman(att, IG) median = {agr.spearman_att_ig.median():.3f}",
                  f"    IG completeness gap: median |gap| = {agr.ig_completeness_gap.abs().median():.2e} "
                  f"(prediction change {agr.ig_delta.abs().median():.2e}; increase --ig-steps if large)"]
        agr.groupby("fold")[["spearman_att_absig", "topk_overlap"]].median().to_csv(out / "ig_agreement_by_fold.csv")
    else:
        crit2 = False; lines.append("[2] too few patients for the IG agreement test")

    # 3) pathomic clustering of selected tiles on nuclear features
    feats = [f for f in PRIMARY if f in df and df[f].notna().mean() > 0.5]
    X = df[feats].copy(); X = X.fillna(X.median()); X = ((X - X.mean()) / X.std().replace(0, 1)).to_numpy()
    lines.append("")
    if len(X) >= 50 and feats:
        rng = np.random.default_rng(a.seed)
        sub = rng.choice(len(X), min(len(X), 5000), replace=False)
        best = max(range(3, 9), key=lambda c: silhouette_score(
            X[sub], KMeans(c, n_init=10, random_state=a.seed).fit_predict(X[sub])))
        km = KMeans(best, n_init=10, random_state=a.seed).fit(X)
        df["pathomic_cluster"] = km.labels_
        ct = pd.crosstab(df.pathomic_cluster, df.group)
        enr = cluster_enrichment(df)          # patient-level test (tiles are not independent)
        enr.to_csv(out / "cluster_enrichment_patient_level.csv", index=False)
        prof = pd.DataFrame(km.cluster_centers_, columns=feats)
        prof.insert(0, "n_tiles", ct.sum(axis=1).to_numpy())
        prof.insert(1, "frac_high_attention", (ct["high"] / ct.sum(axis=1)).to_numpy() if "high" in ct else np.nan)
        prof.insert(2, "mean_ig", df.groupby("pathomic_cluster").ig.mean().to_numpy())
        prof.to_csv(out / "pathomic_clusters.csv", index_label="cluster")
        df[["tile_png", "patient", "slide_id", "group", "pathomic_cluster"]].to_csv(out / "tile_clusters.csv", index=False)
        lines.append(f"[3] pathomic clustering: k={best} (silhouette), {(enr.q_bh < a.alpha).sum()}/{len(enr)} clusters enriched in high vs low attention "
                     f"(patient-level Wilcoxon, BH q < {a.alpha})")
        for c, r in prof.sort_values("frac_high_attention", ascending=False).iterrows():
            top = r[feats].abs().sort_values(ascending=False).index[:3]
            lines.append(f"    cluster {c}: n={int(r.n_tiles)}, {r.frac_high_attention:.0%} high-attention; "
                         + ", ".join(f"{f} {r[f]:+.1f}sd" for f in top))
        montage(df, a.out / "tiles" / "png", out / "cluster_montages", a.seed)
    else:
        lines.append("[3] too few tiles for clustering")

    # figure: forest plot
    if len(tests):
        t = tests.dropna(subset=["std_diff"]).iloc[::-1]
        fig, ax = plt.subplots(figsize=(7, 0.35 * len(t) + 1.5))
        col = ["tab:red" if q < a.alpha else "grey" for q in t.q_bh]
        ax.barh(t.feature, t.std_diff, color=col); ax.axvline(0, c="k", lw=0.8)
        ax.set_xlabel("high - low attention (patient-mean difference / tile SD)")
        ax.set_title(f"Aim 2: {a.target} attention (red: BH q < {a.alpha})")
        fig.tight_layout(); fig.savefig(out / "high_vs_low_forest.png", dpi=150); plt.close(fig)

    lines += ["", f"SUCCESS criterion 1 (nuclear features differ, q<{a.alpha}): {'MET' if crit1 else 'NOT MET'}",
              f"SUCCESS criterion 2 (attention agrees with IG on held-out patients; consistency check only: IG flows through the attention weights, so some agreement is built in and this is not independent evidence): {'MET' if crit2 else 'NOT MET'}",
              "", "Limitations: lymphocytes = HoVer-Net PanNuke 'inflammatory' class; mitoses are not detected by "
              "HoVer-Net and are not quantified; tiles ranked within slide from patient-level attention."]
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def montage(df, png_dir, out, seed, n=16, px=128):
    from PIL import Image
    out.mkdir(parents=True, exist_ok=True)
    for c, g in df.groupby("pathomic_cluster"):
        g = g.sample(min(n, len(g)), random_state=seed)
        side = int(np.ceil(np.sqrt(len(g))))
        canvas = Image.new("RGB", (side * px, side * px), "white")
        for i, p in enumerate(g.tile_png):
            if (png_dir / p).exists():
                canvas.paste(Image.open(png_dir / p).convert("RGB").resize((px, px)), ((i % side) * px, (i // side) * px))
        canvas.save(out / f"cluster_{c}.png")


# ----------------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, type=Path, help="05_train.py run dir (fold_*/attention.h5 + best.pt)")
    p.add_argument("--stage", required=True,
                   choices=["select", "heatmaps", "tiles", "hovernet", "features", "stats", "all"])
    p.add_argument("--bags", type=Path, help="bags.csv (default: the one in <run>/config.json)")
    p.add_argument("--out", type=Path, help="output dir (default <run>/aim2)")
    p.add_argument("--slide-dir", type=Path, default=Path("data"))
    p.add_argument("--target", default="DNA_damage", help="model output to explain")
    p.add_argument("--k", type=int, default=10, help="top-K and bottom-K tiles per slide")
    p.add_argument("--min-tiles", type=int, default=50, help="skip slides with fewer tiles")
    p.add_argument("--folds", type=int, nargs="*")
    p.add_argument("--max-patients", type=int, default=0, help="per fold, for quick tests (0 = all)")
    p.add_argument("--ig-steps", type=int, default=32)
    p.add_argument("--ig-baseline", choices=["zeros", "mean"], default="zeros",
                   help="IG baseline: zero features, or the bag's mean tile feature")
    p.add_argument("--device", default="cuda")
    p.add_argument("--n-heatmaps", type=int, default=20, help="patients to draw (0 = all)")
    p.add_argument("--tile-mpp", type=float, default=0.25, help="um/px of PNGs for HoVer-Net (PanNuke = 0.25)")
    p.add_argument("--hovernet-dir"); p.add_argument("--hovernet-ckpt")
    p.add_argument("--hovernet-python", default=sys.executable)
    p.add_argument("--hovernet-gpu", default="0"); p.add_argument("--hovernet-batch", type=int, default=32)
    p.add_argument("--min-nuclei", type=int, default=5, help="min neoplastic nuclei for tumour-nucleus features")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    a.run = a.run.resolve()
    cfg = json.loads((a.run / "config.json").read_text()) if (a.run / "config.json").exists() else {}
    a.bags = a.bags or Path(cfg.get("bags", ""))
    a.out = (a.out or a.run / "aim2").resolve(); a.out.mkdir(parents=True, exist_ok=True)
    if a.device.startswith("cuda"):
        import torch
        if not torch.cuda.is_available():
            print("CUDA not available, using CPU"); a.device = "cpu"
    stages = ["select", "heatmaps", "tiles", "hovernet", "features", "stats"] if a.stage == "all" else [a.stage]
    for s in stages:
        print(f"===== {s}", flush=True)
        globals()[f"stage_{s}"](a, cfg)


if __name__ == "__main__":
    main()
