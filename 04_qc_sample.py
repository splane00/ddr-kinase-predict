#!/usr/bin/env python3
"""
QC the WSI -> ABMIL preprocessing outputs and confirm the data set is ready for training.

Reads the output directory of 03_normalize.py (bags.csv, splits.csv, slide_qc.tsv,
pt_files/, h5_files/) and runs:

  Pipeline     every selected slide accounted for; errors, missing files, stain-fit failures,
               slides whose mpp came from objective power or a default instead of metadata
  Consistency  all h5 files share target_mpp / patch_size / stain method
  Bags         each bag loads, is 2-D float, matches n_tiles and h5 coords, shares one feature dim,
               has no NaN/Inf, no all-zero or constant (dead) tiles, no duplicate bags,
               and is large enough (--min-tiles); very large bags flagged for GPU memory
  Stain        per-slide H/E stain vectors and maxC outliers (robust z on angle to the cohort median)
  Tissue       slides with outlying tissue fraction or tile count
  Targets      target columns present, numeric, missing-value rate, near-constant targets
  Splits       no patient in more than one fold, every fold populated, cancer types spread over folds,
               tissue source site (TSS) overlap across folds reported (site batch effects)
  Coverage     optional: how many slides in matched_slides.tsv made it into bags
  Smoke test   optional (--smoke-test): gated-attention ABMIL forward/backward on a few bags

Every check reports PASS / WARN / FAIL. Exit code 1 if anything FAILs (or WARNs with --strict).
Writes qc_report.txt and qc_flagged_slides.tsv to --outdir (default: <data dir>/qc).
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import h5py
except ImportError:
    h5py = None


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="output dir of 03_normalize.py")
    p.add_argument("--matched", help="matched_slides.tsv, to check coverage")
    p.add_argument("--targets", nargs="*", help="target columns to require (default: all non-meta columns of bags.csv)")
    p.add_argument("--outdir", help="where to write the QC report (default <data>/qc)")
    p.add_argument("--min-tiles", type=int, default=16, help="bags smaller than this are flagged")
    p.add_argument("--max-tiles-warn", type=int, default=50000, help="bags larger than this are flagged (GPU memory)")
    p.add_argument("--max-target-missing", type=float, default=0.05, help="max fraction of bags missing a target")
    p.add_argument("--outlier-z", type=float, default=4.0, help="robust z-score cut-off for outliers")
    p.add_argument("--sample", type=int, default=0, help="only load N random bags (0 = all)")
    p.add_argument("--smoke-test", action="store_true", help="run an ABMIL forward/backward pass on a few bags")
    p.add_argument("--strict", action="store_true", help="treat warnings as failures")
    return p.parse_args()


class Report:
    def __init__(self):
        self.lines, self.counts = [], defaultdict(int)
        self.flags = []                     # (slide_id, check, detail, level)

    def section(self, title):
        self.out("")
        self.out(f"--- {title}")

    def out(self, s=""):
        print(s)
        self.lines.append(s)

    def check(self, level, msg, details=None, max_details=10):
        self.counts[level] += 1
        self.out(f"[{level}] {msg}")
        for d in (details or [])[:max_details]:
            self.out(f"         {d}")
        if details and len(details) > max_details:
            self.out(f"         ... {len(details) - max_details} more (see qc_flagged_slides.tsv)")

    def flag(self, slide_id, check, detail, level="WARN"):
        self.flags.append((slide_id, check, detail, level))


def robust_z(x):
    x = np.asarray(x, float)
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med)) * 1.4826
    return (x - med) / mad if mad > 0 else np.zeros_like(x)


def flag_list(r, ids, check, detail, level):
    for i in ids:
        r.flag(i, check, detail(i) if callable(detail) else detail, level)
    return [f"{i}: {detail(i) if callable(detail) else detail}" for i in ids]


# ---------------------------------------------------------------- checks

def check_files(r, data):
    r.section("Files")
    need = ["bags.csv", "slide_qc.tsv", "splits.csv"]
    missing = [f for f in need if not (data / f).exists()]
    if missing:
        r.check("FAIL", f"missing pipeline outputs: {', '.join(missing)}")
    else:
        r.check("PASS", "bags.csv, slide_qc.tsv, splits.csv present")
    return "bags.csv" not in missing


def check_pipeline(r, qc):
    r.section("Pipeline status (slide_qc.tsv)")
    status = qc["status"].fillna("unknown")
    ok = status.str.startswith("ok")
    r.out(f"Slides selected: {len(qc)}   processed OK: {ok.sum()}   failed/missing: {(~ok).sum()}")
    if (~ok).any():
        kinds = status[~ok].str.split(":").str[0].value_counts()
        det = flag_list(r, qc.loc[~ok, "slide_id"], "pipeline", lambda i: status[qc["slide_id"] == i].iloc[0], "FAIL")
        lvl = "WARN" if ok.mean() >= 0.95 else "FAIL"
        r.check(lvl, f"{(~ok).sum()} slides not processed ({', '.join(f'{k}: {v}' for k, v in kinds.items())})", det)
    else:
        r.check("PASS", "all selected slides processed")

    good = qc[ok]
    if "stain_fit" in good:
        bad = good[good["stain_fit"].astype(str).str.startswith("failed")]
        if len(bad):
            r.check("WARN", f"{len(bad)} slides have no stain normalisation (Macenko fit failed)",
                    flag_list(r, bad["slide_id"], "stain_fit", "tiles left unnormalised", "WARN"))
        else:
            r.check("PASS", "Macenko stain fit succeeded on every slide")
    if "mpp_source" in good:
        src = good["mpp_source"].fillna("unknown")
        bad = good[~src.eq("metadata")]
        if len(bad):
            r.check("WARN", f"{len(bad)} slides: resolution not from mpp metadata "
                            f"({', '.join(f'{k}: {v}' for k, v in src[~src.eq('metadata')].value_counts().items())})",
                    flag_list(r, bad["slide_id"], "mpp_source", lambda i: src[good["slide_id"] == i].iloc[0], "WARN"))
        else:
            r.check("PASS", "mpp read from slide metadata for every slide")
    missing_qc = good.columns.difference(["slide_id"]).empty or ("mpp" in good and good["mpp"].isna().any())
    if missing_qc:
        r.check("WARN", "some OK slides lack QC details (processed by an older run); re-run with --overwrite to refresh")


def check_stain_and_tissue(r, qc, z):
    r.section("Stain vectors and tissue")
    good = qc[qc["status"].fillna("").str.startswith("ok")]
    if "stain_H" in good and good["stain_H"].notna().sum() >= 5:
        g = good.dropna(subset=["stain_H", "stain_E"])
        H = np.array([json.loads(v) for v in g["stain_H"]])
        E = np.array([json.loads(v) for v in g["stain_E"]])
        out = []
        for name, M in (("H", H), ("E", E)):
            med = np.median(M, axis=0)
            med /= np.linalg.norm(med)
            ang = np.degrees(np.arccos(np.clip(M @ med, -1, 1)))
            rz = robust_z(ang)
            idx = np.where((rz > z) & (ang > 5))[0]          # >5 deg so tight cohorts don't over-flag
            out += [(g["slide_id"].iloc[i], f"{name} vector {ang[i]:.1f} deg from cohort median (z={rz[i]:.1f})")
                    for i in idx]
            r.out(f"{name} stain angle to cohort median: median {np.median(ang):.1f} deg, max {ang.max():.1f} deg")
        if "maxC" in g:
            C = np.array([json.loads(v) for v in g["maxC"]])
            for k, name in enumerate(("H", "E")):
                rz = robust_z(np.log(C[:, k] + 1e-6))
                out += [(g["slide_id"].iloc[i], f"{name} maxC {C[i, k]:.2f} (z={rz[i]:.1f})")
                        for i in np.where(np.abs(rz) > z)[0]]
        if out:
            for sid, d in out:
                r.flag(sid, "stain_outlier", d)
            r.check("WARN", f"{len(out)} stain-vector outliers: inspect thumbnails (pen marks, IHC, poor fit)",
                    [f"{s}: {d}" for s, d in out])
        else:
            r.check("PASS", "no stain-vector outliers")
    else:
        r.check("INFO", "fewer than 5 slides with stain vectors; outlier check skipped")

    if "tissue_frac_slide" in good and good["tissue_frac_slide"].notna().sum() >= 5:
        tf = pd.to_numeric(good["tissue_frac_slide"], errors="coerce")
        rz = robust_z(tf)
        bad = good.loc[(np.abs(rz) > z) | (tf < 0.01) | (tf > 0.95), "slide_id"]
        if len(bad):
            r.check("WARN", f"{len(bad)} slides with unusual tissue fraction (mask may be wrong)",
                    flag_list(r, bad, "tissue_frac",
                              lambda i: f"tissue fraction {tf[good['slide_id'] == i].iloc[0]:.3f}", "WARN"))
        else:
            r.check("PASS", f"tissue fraction in range (median {tf.median():.2f})")


def check_bags(r, bags, data, a):
    r.section("Feature bags")
    dup = bags["slide_id"][bags["slide_id"].duplicated()]
    if len(dup):
        r.check("FAIL", f"{len(dup)} duplicate slide_id rows in bags.csv", list(dup))
    else:
        r.check("PASS", f"{len(bags)} unique slides in bags.csv ({bags['patient'].nunique()} patients)")

    paths = bags["bag_path"].map(lambda p: Path(p) if Path(p).is_absolute() else data / p)
    exists = paths.map(Path.exists)
    if (~exists).any():
        r.check("FAIL", f"{(~exists).sum()} bag files missing on disk",
                flag_list(r, bags.loc[~exists, "slide_id"], "bag_missing", "file not found", "FAIL"))
    else:
        r.check("PASS", "all bag files exist")

    todo = bags[exists]
    if a.sample and len(todo) > a.sample:
        todo = todo.sample(a.sample, random_state=0)
        r.out(f"(loading a random sample of {a.sample} bags)")

    torch = None
    if todo["bag_path"].str.endswith(".pt").any():
        try:
            import torch
        except ImportError:
            r.check("FAIL", "bags are .pt files but torch is not installed")
            return {}

    dims, stats, h5_attrs, signatures = defaultdict(list), {}, defaultdict(lambda: defaultdict(list)), {}
    problems = defaultdict(list)
    for row, path in zip(todo.itertuples(index=False), paths[exists].loc[todo.index]):
        sid = row.slide_id
        try:
            if path.suffix == ".pt":
                x = torch.load(path, map_location="cpu", weights_only=True)
                x = x.numpy() if hasattr(x, "numpy") else np.asarray(x)
            else:
                with h5py.File(path) as f:
                    if "features" not in f:
                        problems["no_features"].append(sid)
                        continue
                    x = f["features"][:]
        except Exception as e:
            problems["unreadable"].append(f"{sid}: {e}")
            r.flag(sid, "bag_unreadable", str(e), "FAIL")
            continue
        if x.ndim != 2:
            problems["bad_shape"].append(f"{sid}: shape {x.shape}")
            r.flag(sid, "bag_shape", str(x.shape), "FAIL")
            continue
        n, d = x.shape
        dims[d].append(sid)
        if not np.issubdtype(x.dtype, np.floating):
            problems["dtype"].append(f"{sid}: {x.dtype}")
        nonfinite = ~np.isfinite(x)
        if nonfinite.any():
            problems["nonfinite"].append(f"{sid}: {nonfinite.any(axis=1).sum()} tiles with NaN/Inf")
            r.flag(sid, "nonfinite", f"{nonfinite.any(axis=1).sum()} tiles NaN/Inf", "FAIL")
            x = np.nan_to_num(x)
        if "n_tiles" in bags and not pd.isna(row.n_tiles) and int(row.n_tiles) != n:
            problems["count_mismatch"].append(f"{sid}: bags.csv n_tiles={row.n_tiles}, bag has {n}")
            r.flag(sid, "count_mismatch", f"{row.n_tiles} vs {n}", "FAIL")
        zero = (np.abs(x).sum(axis=1) == 0).sum()
        if zero:
            problems["zero_tiles"].append(f"{sid}: {zero} all-zero tiles")
            r.flag(sid, "zero_tiles", f"{zero}", "WARN")
        if n > 1 and float(x.std(axis=0).max()) < 1e-6:
            problems["constant"].append(f"{sid}: all tiles identical (dead encoder / blank tiles)")
            r.flag(sid, "constant_bag", "all tiles identical", "FAIL")
        stats[sid] = dict(n=n, d=d, mean=float(x.mean()), std=float(x.std()))
        signatures[sid] = np.round(x.mean(axis=0)[:32], 5).tobytes() + str(n).encode()

        h5 = data / "h5_files" / f"{sid}.h5"
        if h5py and h5.exists():
            with h5py.File(h5) as f:
                if "coords" in f:
                    c = f["coords"]
                    if len(c) != n:
                        problems["coords_mismatch"].append(f"{sid}: {len(c)} coords vs {n} features")
                        r.flag(sid, "coords_mismatch", f"{len(c)} vs {n}", "FAIL")
                    if len(np.unique(c[:], axis=0)) != len(c):
                        problems["dup_coords"].append(f"{sid}: duplicate tile coordinates")
                        r.flag(sid, "dup_coords", "", "WARN")
                    for k in ("target_mpp", "patch_size", "stain"):
                        if k in c.attrs:
                            v = c.attrs[k]
                            h5_attrs[k][str(v.decode() if isinstance(v, bytes) else v)].append(sid)

    fail_kinds = {"unreadable": "unreadable bags", "bad_shape": "bags not 2-D",
                  "nonfinite": "bags with NaN/Inf", "count_mismatch": "tile count differs from bags.csv",
                  "coords_mismatch": "h5 coords differ from feature count", "constant": "constant bags",
                  "dtype": "non-float features", "no_features": "h5 bags without a 'features' dataset"}
    warn_kinds = {"zero_tiles": "bags with all-zero tiles", "dup_coords": "bags with duplicate coordinates"}
    for k, label in fail_kinds.items():
        if problems[k]:
            r.check("FAIL", f"{len(problems[k])} {label}", problems[k])
    for k, label in warn_kinds.items():
        if problems[k]:
            r.check("WARN", f"{len(problems[k])} {label}", problems[k])
    if stats and not any(problems[k] for k in fail_kinds):
        r.check("PASS", f"{len(stats)} bags load cleanly (2-D float, finite, counts match coords)")

    if len(dims) > 1:
        r.check("FAIL", "feature dimension differs between bags: "
                + ", ".join(f"{d}-d: {len(v)} slides" for d, v in dims.items()))
    elif dims:
        r.check("PASS", f"feature dimension {next(iter(dims))} for every bag")

    for k, vals in h5_attrs.items():
        if len(vals) > 1:
            # stain: slides whose Macenko fit failed are stored as 'none' and already reported as a WARN above
            r.check("WARN" if k == "stain" else "FAIL", f"h5 '{k}' differs between slides: "
                    + ", ".join(f"{v} ({len(s)} slides)" for v, s in vals.items()))
        elif vals:
            r.check("PASS", f"h5 {k} = {next(iter(vals))} for every slide")
        if k == "stain" and "none" in vals and len(vals) == 1:
            r.check("WARN", "no slide was stain-normalised (stain = none)")

    seen = defaultdict(list)
    for sid, sig in signatures.items():
        seen[sig].append(sid)
    dups = [v for v in seen.values() if len(v) > 1]
    if dups:
        r.check("FAIL", f"{len(dups)} groups of slides have identical features (same slide processed twice?)",
                [", ".join(g) for g in dups])

    if stats:
        n = pd.Series({k: v["n"] for k, v in stats.items()})
        r.out(f"Tiles per bag: min {n.min()}, median {n.median():.0f}, mean {n.mean():.0f}, max {n.max()}, "
              f"total {n.sum()}")
        small = n[n < a.min_tiles].index
        if len(small):
            r.check("WARN", f"{len(small)} bags with < {a.min_tiles} tiles (little tissue / bad mask)",
                    flag_list(r, small, "small_bag", lambda i: f"{n[i]} tiles", "WARN"))
        big = n[n > a.max_tiles_warn].index
        if len(big):
            d = next(iter(dims))
            r.check("WARN", f"{len(big)} bags > {a.max_tiles_warn} tiles; largest needs "
                    f"~{n.max() * d * 4 / 1e9:.2f} GB as fp32: consider --max-patches or tile sampling",
                    flag_list(r, big, "large_bag", lambda i: f"{n[i]} tiles", "WARN"))
        mz = robust_z([v["mean"] for v in stats.values()])
        sz = robust_z([v["std"] for v in stats.values()])
        out = [sid for sid, a_, b_ in zip(stats, mz, sz) if abs(a_) > a.outlier_z * 2 or abs(b_) > a.outlier_z * 2]
        if len(stats) >= 5 and out:
            r.check("WARN", f"{len(out)} bags with outlying feature mean/std (check tiles & thumbnail)",
                    flag_list(r, out, "feature_outlier", "feature mean/std outlier", "WARN"))
    return stats


def check_targets(r, bags, a):
    r.section("Targets")
    meta = {"slide_id", "patient", "TumorType", "n_tiles", "bag_path", "fold"}
    cols = a.targets if a.targets else [c for c in bags.columns if c not in meta]
    if not cols:
        r.check("WARN", "no target columns in bags.csv (pass --targets to 03_normalize.py, "
                        "or TumorType will be the only label)")
        return
    missing = [c for c in cols if c not in bags.columns]
    if missing:
        r.check("FAIL", f"required target columns missing: {missing}")
        cols = [c for c in cols if c in bags.columns]
    rows, n_issues = [], 0
    for c in cols:
        v = pd.to_numeric(bags[c], errors="coerce")
        non_num = bags[c].notna() & v.isna()
        miss = v.isna().mean()
        rows.append(dict(target=c, n=v.notna().sum(), missing=f"{miss:.1%}", mean=v.mean(), sd=v.std(),
                         min=v.min(), max=v.max()))
        n_issues += bool(non_num.any()) + (miss > a.max_target_missing) \
            + (v.notna().sum() > 1 and (v.std() < 1e-8 or v.nunique() < 3))
        if non_num.any():
            r.check("FAIL", f"target {c}: {non_num.sum()} non-numeric values")
        if miss > a.max_target_missing:
            r.check("FAIL" if miss > 0.5 else "WARN", f"target {c}: {miss:.1%} of bags missing a value",
                    flag_list(r, bags.loc[v.isna(), "slide_id"], f"missing_{c}", "no target", "WARN"))
        if v.notna().sum() > 1 and (v.std() < 1e-8 or v.nunique() < 3):
            r.check("FAIL", f"target {c} is (near-)constant")
    r.out(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    if not n_issues and not missing:
        r.check("PASS", f"{len(cols)} numeric targets, missing rate <= {a.max_target_missing:.0%}")


def check_splits(r, bags, splits):
    r.section("Splits")
    if "fold" not in bags or bags["fold"].isna().all():
        r.check("FAIL", "bags.csv has no fold assignment")
        return
    if bags["fold"].isna().any():
        r.check("FAIL", f"{bags['fold'].isna().sum()} bags without a fold")
    leak = bags.groupby("patient")["fold"].nunique()
    leak = leak[leak > 1]
    if len(leak):
        r.check("FAIL", f"{len(leak)} patients appear in more than one fold (train/test leakage)", list(leak.index))
    else:
        r.check("PASS", "no patient spans more than one fold")
    if splits is not None:
        m = bags.drop_duplicates("patient").merge(splits, on="patient", how="left", suffixes=("", "_s"))
        bad = m[m["fold"] != m["fold_s"]]
        if len(bad):
            r.check("FAIL", f"{len(bad)} patients: fold in bags.csv disagrees with splits.csv")
    folds = sorted(bags["fold"].dropna().unique())
    ct = pd.crosstab(bags.drop_duplicates("patient")["TumorType"], bags.drop_duplicates("patient")["fold"])
    per_fold = ct.sum()
    r.out("Patients per fold: " + ", ".join(f"{int(f)}: {n}" for f, n in per_fold.items()))
    if per_fold.min() == 0 or len(folds) < 2:
        r.check("FAIL", "at least one fold is empty")
    elif per_fold.max() > 1.5 * per_fold.min():
        r.check("WARN", "fold sizes are unbalanced (max > 1.5x min)")
    else:
        r.check("PASS", f"{len(folds)} folds, balanced sizes")
    absent = ct[(ct == 0).any(axis=1)]
    if len(absent):
        r.check("WARN", f"{len(absent)} cancer types missing from at least one fold "
                        f"(too few patients to stratify)",
                [f"{t}: {dict(row)}" for t, row in absent.iterrows()])
    else:
        r.check("PASS", "every cancer type is present in every fold")

    # TCGA tissue source site (barcode chars 6-7) shared across folds -> site/stain batch effects can leak
    tss = bags.drop_duplicates("patient").assign(tss=lambda d: d["patient"].str[5:7])
    multi = tss.groupby("tss")["fold"].nunique()
    shared = (multi > 1).sum()
    r.check("WARN" if shared else "PASS", f"{tss['tss'].nunique()} tissue source sites; {shared} span multiple folds. "
                    "Site-preserved splits (Howard et al. 2021) give a stricter estimate of generalisation.")


def check_coverage(r, bags, matched_path, qc):
    r.section("Coverage vs matched_slides.tsv")
    m = pd.read_csv(matched_path, sep="\t", dtype=str)
    m["slide_id"] = m["filename"].map(lambda f: Path(f).stem)
    selected = set(qc["slide_id"])
    sel = m[m["slide_id"].isin(selected)]
    r.out(f"Matched slides: {len(m)} ({m['patient'].nunique()} patients); selected for processing: {len(sel)}; "
          f"in bags: {bags['slide_id'].isin(m['slide_id']).sum()}")
    pts_m = set(m["patient"])
    pts_b = set(bags["patient"])
    lost = pts_m - pts_b
    r.out(f"Patients with >=1 bag: {len(pts_b & pts_m)} / {len(pts_m)}")
    if lost:
        by_type = m[m["patient"].isin(lost)].drop_duplicates("patient")["TumorType"].value_counts()
        r.check("INFO", f"{len(lost)} matched patients have no bag "
                        f"(mostly: {', '.join(f'{k} {v}' for k, v in by_type.head(5).items())})")
    stray = set(bags["slide_id"]) - set(m["slide_id"])
    if stray:
        r.check("FAIL", f"{len(stray)} bags are not in matched_slides.tsv (stale outputs?)", sorted(stray))
    else:
        r.check("PASS", "every bag corresponds to a matched slide")


def smoke_test(r, bags, data, targets, dim):
    r.section("ABMIL smoke test")
    try:
        import torch
        import torch.nn as nn
    except ImportError:
        r.check("WARN", "torch not installed; smoke test skipped")
        return

    class GatedABMIL(nn.Module):           # Ilse et al. 2018
        def __init__(self, d, h=256, out=1):
            super().__init__()
            self.fc = nn.Sequential(nn.Linear(d, h), nn.ReLU())
            self.a, self.b = nn.Linear(h, 128), nn.Linear(h, 128)
            self.w = nn.Linear(128, 1)
            self.head = nn.Linear(h, out)

        def forward(self, x):
            h = self.fc(x)
            att = torch.softmax(self.w(torch.tanh(self.a(h)) * torch.sigmoid(self.b(h))).T, dim=1)
            return self.head(att @ h), att

    n_out = max(1, len(targets))
    model = GatedABMIL(dim, out=n_out)
    opt = torch.optim.Adam(model.parameters(), 1e-4)
    failed = {f[0] for f in r.flags if f[3] == "FAIL"}
    rows = bags[~bags["slide_id"].isin(failed)]
    rows = rows.sample(min(4, len(rows)), random_state=0)
    try:
        losses = []
        for row in rows.itertuples(index=False):
            p = Path(row.bag_path)
            p = p if p.is_absolute() else data / p
            x = torch.load(p, map_location="cpu", weights_only=True).float() if p.suffix == ".pt" \
                else torch.from_numpy(h5py.File(p)["features"][:]).float()
            y = torch.tensor([[float(getattr(row, t)) if t in rows.columns and pd.notna(getattr(row, t)) else 0.0
                               for t in targets]] if targets else [[0.0]])
            pred, att = model(x)
            loss = nn.functional.mse_loss(pred, y)
            opt.zero_grad()
            loss.backward()
            grads_ok = all(torch.isfinite(q.grad).all() for q in model.parameters() if q.grad is not None)
            if not (torch.isfinite(loss) and grads_ok and abs(att.sum().item() - 1) < 1e-4):
                raise RuntimeError(f"non-finite loss/gradients or bad attention on {row.slide_id}")
            opt.step()
            losses.append(loss.item())
        r.check("PASS", f"gated ABMIL ({dim}->{n_out}) forward/backward OK on {len(rows)} bags "
                        f"(losses {', '.join(f'{l:.3f}' for l in losses)})")
    except Exception as e:
        r.check("FAIL", f"smoke test failed: {e}")


# ---------------------------------------------------------------- main

def main():
    a = parse_args()
    data = Path(a.data).resolve()
    out = Path(a.outdir) if a.outdir else data / "qc"
    out.mkdir(parents=True, exist_ok=True)
    r = Report()
    r.out("=" * 72)
    r.out(f"ABMIL training-readiness QC: {data}")
    r.out("=" * 72)

    if not check_files(r, data):
        finish(r, out, a)
        return
    bags = pd.read_csv(data / "bags.csv")
    qc = pd.read_csv(data / "slide_qc.tsv", sep="\t", dtype={"status": str})
    splits = pd.read_csv(data / "splits.csv") if (data / "splits.csv").exists() else None
    if bags.empty:
        r.check("FAIL", "bags.csv is empty: nothing to train on")
        finish(r, out, a)
        return

    check_pipeline(r, qc)
    check_stain_and_tissue(r, qc, a.outlier_z)
    stats = check_bags(r, bags, data, a)
    check_targets(r, bags, a)
    check_splits(r, bags, splits)
    if a.matched:
        check_coverage(r, bags, a.matched, qc)

    r.section("Cohort")
    r.out(f"Slides: {len(bags)}   patients: {bags['patient'].nunique()}   cancer types: {bags['TumorType'].nunique()}")
    r.out(bags.drop_duplicates("patient")["TumorType"].value_counts().rename("patients").to_frame().T.to_string())

    if a.smoke_test and stats:
        meta = {"slide_id", "patient", "TumorType", "n_tiles", "bag_path", "fold"}
        targets = a.targets or [c for c in bags.columns if c not in meta]
        dim = pd.Series([v["d"] for v in stats.values()]).mode()[0]
        ok = bags[bags["slide_id"].map(lambda i: stats.get(i, {}).get("d") == dim)]
        smoke_test(r, ok, data, targets, int(dim))
    finish(r, out, a)


def finish(r, out, a):
    flags = pd.DataFrame(r.flags, columns=["slide_id", "check", "detail", "level"])
    flags.to_csv(out / "qc_flagged_slides.tsv", sep="\t", index=False)
    failed = r.counts["FAIL"] or (a.strict and r.counts["WARN"])
    r.section("Verdict")
    r.out(f"PASS {r.counts['PASS']}   WARN {r.counts['WARN']}   FAIL {r.counts['FAIL']}   "
          f"flagged slides: {flags['slide_id'].nunique() if len(flags) else 0}")
    r.out("NOT READY for training: fix the FAIL items above." if failed else
          "READY for training" + (" (review warnings)" if r.counts["WARN"] else "") + ".")
    r.out(f"Report: {out / 'qc_report.txt'}   flagged slides: {out / 'qc_flagged_slides.tsv'}")
    (out / "qc_report.txt").write_text("\n".join(r.lines) + "\n")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
