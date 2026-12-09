#!/usr/bin/env python3
"""
07_fix_coords.py - restore tile coordinates in h5_files/*.h5 whose 'coords' dataset is all zeros.

Why: concurrent extraction jobs writing the same slide (two uni_extract arrays on Oct 30-31; pilots +
shards on Nov 3) left many h5 files with features but all-zero coords. Training only uses the
features, but Aim 2 (07_aim2_explain.py) needs coords to locate tiles.

How: tiling in 03_normalize.py is deterministic (tissue_mask -> tile_grid at the stored patch_size /
target_mpp, --tissue-thresh 0.5, no --max-patches), so coords are regenerated with 03_normalize.py's
own functions. Safety checks:
  1. regenerated coords must EXACTLY equal the stored coords on --verify-n slides whose coords are intact;
  2. a repaired slide must give exactly as many tiles as it has feature rows (else it is skipped);
  3. nothing is written without --apply; only all-zero 'coords' datasets are overwritten, in place,
     same shape and attrs.

Usage:
  python 07_fix_coords.py --data abmil_data_uni                # dry run + verification report
  python 07_fix_coords.py --data abmil_data_uni --apply        # write repaired coords
"""
import argparse
import importlib.util
import os
import random
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

N03 = None


def load_03(path):
    spec = importlib.util.spec_from_file_location("normalize03", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def init(p03):
    global N03
    N03 = load_03(p03)


def info(h5):
    with h5py.File(h5, "r") as f:
        c = f["coords"][:]
        at = dict(f["coords"].attrs)
        n_feat = len(f["features"]) if "features" in f else None
    if n_feat is None:
        pt = h5.parent.parent / "pt_files" / (h5.stem + ".pt")
        if pt.exists():
            import torch
            n_feat = len(torch.load(pt, map_location="cpu", weights_only=True))
    return c, at, n_feat


def regenerate(job):
    h5, svs, thresh, default_mpp = job
    try:
        c, at, n_feat = info(h5)
        slide = N03.openslide.OpenSlide(str(svs))
        mpp0, _ = N03.slide_mpp(slide, default_mpp)
        mask, mask_ds, _ = N03.tissue_mask(slide)
        new, _, step0 = N03.tile_grid(slide, mask, mask_ds, mpp0, float(at["target_mpp"]),
                                      int(at["patch_size"]), thresh)
        slide.close()
        return dict(h5=str(h5), stored_zero=bool(np.abs(c).max() == 0), n_stored=len(c), n_feat=n_feat,
                    n_new=len(new), step0_match=bool(np.isclose(step0, at.get("patch_size_level0", step0))),
                    exact_match=bool(len(new) == len(c) and np.array_equal(new, c)), new=new, err="")
    except Exception as e:  # noqa: BLE001
        return dict(h5=str(h5), err=f"{type(e).__name__}: {e}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, type=Path, help="feature dir with h5_files/ (e.g. abmil_data_uni)")
    p.add_argument("--slide-dir", type=Path, default=Path("data"))
    p.add_argument("--normalize-script", type=Path, default=Path("03_normalize.py"))
    p.add_argument("--tissue-thresh", type=float, default=0.5, help="must match the extraction run")
    p.add_argument("--default-mpp", type=float, default=None)
    p.add_argument("--verify-n", type=int, default=20, help="intact slides to check exact reproduction on")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--apply", action="store_true", help="write repaired coords (default: dry run)")
    a = p.parse_args()

    files = sorted((a.data / "h5_files").glob("*.h5"))
    zero, ok = [], []
    for h in files:
        with h5py.File(h, "r") as f:
            (zero if np.abs(f["coords"][:]).max() == 0 else ok).append(h)
    print(f"{a.data}: {len(files)} h5 files, {len(zero)} with all-zero coords, {len(ok)} intact")
    if not zero:
        return
    slides = {}
    for s in a.slide_dir.rglob("*.svs"):
        slides.setdefault(s.stem, s)
    random.seed(0)
    ver = random.sample(ok, min(a.verify_n, len(ok)))
    jobs = [(h, slides.get(h.stem), a.tissue_thresh, a.default_mpp) for h in ver + zero]
    missing = [j[0].name for j in jobs if j[1] is None]
    jobs = [j for j in jobs if j[1] is not None]
    if missing:
        print(f"  {len(missing)} slides without .svs under {a.slide_dir} (skipped), e.g. {missing[:3]}")

    with Pool(a.workers, initializer=init, initargs=(str(a.normalize_script),)) as pool:
        res = []
        for i, r in enumerate(pool.imap_unordered(regenerate, jobs), 1):
            res.append(r)
            if i % 100 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)
    by = {r["h5"]: r for r in res}
    vres = [by[str(h)] for h in ver if str(h) in by]
    n_exact = sum(r.get("exact_match", False) for r in vres)
    errs = [r for r in res if r["err"]]
    print(f"verification on intact slides: {n_exact}/{len(vres)} regenerate the stored coords exactly")
    if errs:
        print(f"  {len(errs)} errors, e.g. {errs[0]['h5']}: {errs[0]['err']}")
    if n_exact < len(vres) or not vres:
        sys.exit("ABORT: tiling is not reproduced exactly on intact slides (different 03_normalize.py version "
                 "or settings?). Nothing written.")

    zres = [by[str(h)] for h in zero if str(h) in by and not by[str(h)]["err"]]
    good = [r for r in zres if r["n_new"] == r["n_feat"] == r["n_stored"] and r["step0_match"]]
    bad = [r for r in zres if r not in good]
    print(f"zero-coord slides: {len(good)} repairable (tile count == feature rows), {len(bad)} mismatched (left alone)")
    log = pd.DataFrame([{k: v for k, v in r.items() if k != "new"} for r in res])
    log["repaired"] = False
    if a.apply:
        for r in good:
            with h5py.File(r["h5"], "r+") as f:
                assert np.abs(f["coords"][:]).max() == 0
                f["coords"][...] = r["new"]
            log.loc[log.h5 == r["h5"], "repaired"] = True
        print(f"APPLIED: coords written for {len(good)} slides")
    else:
        print("dry run: re-run with --apply to write")
    out = a.data / "fix_coords_log.csv"
    log.to_csv(out, index=False)
    print(f"log -> {out}")


if __name__ == "__main__":
    main()
