#!/usr/bin/env python3
"""
Normalize matched TCGA WSIs into ABMIL-ready bags.

Takes matched_slides.tsv from 02_match.py and, for every slide:
  1. resolves the .svs on disk (gdc-client layout <uuid>/<filename> or flat)
  2. standardises magnification: tiles are read at a fixed microns-per-pixel (default 0.5 = ~20x)
  3. segments tissue (Otsu on HSV saturation of a thumbnail) and keeps grid tiles above
     --tissue-thresh tissue fraction
  4. stain-normalises tiles with Macenko: stain vectors are fitted once per slide from a sample of
     its tissue tiles, then every tile is mapped onto a shared reference (default reference, or one
     fitted from --reference image)
  5. optionally embeds tiles with a frozen encoder (default: ImageNet ResNet50 truncated after
     layer3 -> 1024-d, as in CLAM) so ABMIL trains on feature bags

Outputs (in --outdir)
  h5_files/<slide>.h5    coords (level-0 x,y), plus 'features' and/or 'imgs' (normalised uint8 tiles)
  pt_files/<slide>.pt    float32 tensor [n_tiles, dim] (only with an encoder)
  thumbs/<slide>.jpg     QC thumbnail with kept tiles outlined
  previews/<slide>.png   --preview-n random slides rendered whole after stain normalisation, plus
                         <slide>_before_after.png (original | normalised) for visual QC
  slide_qc.tsv           per-slide mpp, level used, tissue tiles, stain vectors, status / error
  bags.csv               one row per usable slide: slide_id, patient, TumorType, paths, n_tiles, targets
  splits.csv             patient-level k-fold assignment, site-preserving, stratified by TumorType (no patient or site leakage)

Requires: openslide-python (+ openslide-bin), h5py, numpy, Pillow; torch/torchvision for features.
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter

try:
    import openslide
except ImportError:
    sys.exit("openslide-python is required: pip install openslide-python openslide-bin")
import h5py

# Macenko reference (H&E stain matrix as columns, and 99th-percentile concentrations)
REF_HE = np.array([[0.5626, 0.2159],
                   [0.7201, 0.8012],
                   [0.4062, 0.5581]])
REF_MAXC = np.array([1.9705, 1.0308])
IO = 240          # transmitted light intensity
BETA = 0.15       # OD threshold for "stained" pixels
ALPHA = 1         # percentile for robust extreme angles


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--matched", required=True, help="matched_slides.tsv from 02_match.py")
    p.add_argument("--slide-dir", required=True, help="directory holding the downloaded .svs files")
    p.add_argument("--outdir", default="abmil_data")
    p.add_argument("--targets", help="optional per-patient targets (e.g. pathway_scores_per_patient.tsv)")
    p.add_argument("--slide-types", default="DX", help="slide kinds to keep, comma list or 'all' (default DX)")
    p.add_argument("--mpp", type=float, default=0.5, help="target microns/pixel (0.5 ~ 20x, 0.25 ~ 40x)")
    p.add_argument("--patch-size", type=int, default=256)
    p.add_argument("--tissue-thresh", type=float, default=0.5, help="min tissue fraction per tile")
    p.add_argument("--max-patches", type=int, default=0, help="random cap on tiles per slide (0 = all)")
    p.add_argument("--stain", choices=["macenko", "none"], default="macenko")
    p.add_argument("--reference", help="reference H&E image to fit the Macenko target from")
    p.add_argument("--fit-tiles", type=int, default=64, help="tissue tiles sampled to fit slide stain vectors")
    p.add_argument("--default-mpp", type=float, help="mpp to assume when the slide has no metadata")
    p.add_argument("--encoder", default="resnet50_trunc",
                   help="'resnet50_trunc', 'uni', 'timm:<model name>', or 'none' to save normalised tiles only")
    p.add_argument("--encoder-ckpt", help="local encoder weights (state_dict) for offline nodes")
    p.add_argument("--save-imgs", action="store_true", help="also store normalised tiles in the h5 (large)")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--device", default="cuda", help="torch device for the encoder")
    p.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--overwrite", action="store_true", help="reprocess slides that already have outputs")
    p.add_argument("--limit", type=int, default=0, help="process only the first N slides (debugging)")
    p.add_argument("--no-index", action="store_true",
                   help="process slides only and write slide_qc.<matched>.tsv instead of rewriting "
                        "slide_qc.tsv / bags.csv / splits.csv (for Slurm array shards sharing --outdir; "
                        "run once without it afterwards to build the index)")
    p.add_argument("--preview-n", type=int, default=10, help="random normalised slides to save as PNG (0 = off)")
    p.add_argument("--preview-size", type=int, default=2048, help="longest side of preview PNGs in pixels")
    return p.parse_args()


# ---------------------------------------------------------------- slide geometry

def slide_mpp(slide, default=None):
    props = slide.properties
    mpp = props.get(openslide.PROPERTY_NAME_MPP_X)
    if mpp:
        return float(mpp), "metadata"
    mag = props.get(openslide.PROPERTY_NAME_OBJECTIVE_POWER) or props.get("aperio.AppMag")
    if mag:
        return 10.0 / float(mag), f"objective {mag}x"
    if default:
        return default, "default"
    raise ValueError("slide has no mpp / objective power metadata (use --default-mpp)")


def tissue_mask(slide, max_side=2048):
    """Boolean tissue mask on a thumbnail + its downsample relative to level 0."""
    w, h = slide.dimensions
    thumb = slide.get_thumbnail((max_side, max_side)).convert("RGB")
    ds = w / thumb.size[0]
    hsv = np.asarray(thumb.convert("HSV"))
    sat = hsv[..., 1].astype(np.uint8)
    val = hsv[..., 2]
    t = otsu(sat)
    mask = (sat > max(t, 15)) & (val > 30)               # exclude background and black artefacts
    m = Image.fromarray((mask * 255).astype(np.uint8))
    m = m.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.MinFilter(5))   # close small holes
    m = m.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))   # drop speckle
    return np.asarray(m) > 127, ds, thumb


def otsu(x):
    hist = np.bincount(x.ravel(), minlength=256).astype(float)
    p = hist / hist.sum()
    omega = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_b = (mu[-1] * omega - mu) ** 2 / (omega * (1 - omega))
    return int(np.nanargmax(sigma_b))


def tile_grid(slide, mask, mask_ds, mpp0, target_mpp, patch, thresh):
    """Level-0 top-left coords of non-overlapping tiles with enough tissue."""
    w, h = slide.dimensions
    step0 = patch * target_mpp / mpp0                      # tile size in level-0 pixels
    xs = np.arange(0, w - step0 + 1, step0)
    ys = np.arange(0, h - step0 + 1, step0)
    ii = np.cumsum(np.cumsum(np.pad(mask, ((1, 0), (1, 0))).astype(np.int64), 0), 1)  # integral image
    coords, fracs = [], []
    for y in ys:
        y0, y1 = int(y / mask_ds), max(int((y + step0) / mask_ds), int(y / mask_ds) + 1)
        for x in xs:
            x0, x1 = int(x / mask_ds), max(int((x + step0) / mask_ds), int(x / mask_ds) + 1)
            y1c, x1c = min(y1, mask.shape[0]), min(x1, mask.shape[1])
            area = (y1 - y0) * (x1 - x0)
            s = ii[y1c, x1c] - ii[y0, x1c] - ii[y1c, x0] + ii[y0, x0]
            f = s / area
            if f >= thresh:
                coords.append((int(round(x)), int(round(y))))
                fracs.append(f)
    return np.array(coords, dtype=np.int64).reshape(-1, 2), np.array(fracs), step0


def read_tile(slide, xy, step0, patch):
    level = slide.get_best_level_for_downsample(step0 / patch)
    lds = slide.level_downsamples[level]
    size = int(round(step0 / lds))
    img = slide.read_region((int(xy[0]), int(xy[1])), level, (size, size))
    bg = Image.new("RGB", img.size, (255, 255, 255))
    bg.paste(img, mask=img.split()[3])                     # flatten alpha onto white
    if size != patch:
        bg = bg.resize((patch, patch), Image.BILINEAR)
    return np.asarray(bg)


# ---------------------------------------------------------------- Macenko

def macenko_fit(rgb):
    """Stain matrix (3x2, H then E) and 99th-percentile concentrations from RGB pixels."""
    od = -np.log((rgb.reshape(-1, 3).astype(float) + 1) / IO)
    od = od[(od > BETA).all(axis=1)]
    if len(od) < 500:
        raise ValueError(f"too few stained pixels to fit stain vectors ({len(od)})")
    _, eig = np.linalg.eigh(np.cov(od.T))
    plane = eig[:, 1:3]
    proj = od @ plane
    phi = np.arctan2(proj[:, 1], proj[:, 0])
    lo, hi = np.percentile(phi, ALPHA), np.percentile(phi, 100 - ALPHA)
    v1 = plane @ np.array([np.cos(lo), np.sin(lo)])
    v2 = plane @ np.array([np.cos(hi), np.sin(hi)])
    he = np.array([v1, v2]).T if v1[0] > v2[0] else np.array([v2, v1]).T   # haematoxylin first
    he = he * np.sign(he.sum(axis=0))                      # keep vectors in the positive OD octant
    he /= np.linalg.norm(he, axis=0)
    conc = np.linalg.lstsq(he, od.T, rcond=None)[0]
    return he, np.percentile(conc, 99, axis=1)


def macenko_apply(rgb, he, maxc, ref_he, ref_maxc):
    shape = rgb.shape
    od = -np.log((rgb.reshape(-1, 3).astype(np.float32) + 1) / IO)
    conc = np.linalg.lstsq(he, od.T, rcond=None)[0]
    conc *= (ref_maxc / maxc)[:, None]
    out = IO * np.exp(-ref_he @ conc)
    return np.clip(out.T, 0, 255).astype(np.uint8).reshape(shape)


# ---------------------------------------------------------------- tile workers

_W = {}


def _init_worker(path, step0, patch, stain):
    _W["slide"] = openslide.OpenSlide(path)
    _W.update(step0=step0, patch=patch, stain=stain)


def _read_chunk(xys):
    s = _W["slide"]
    tiles = np.stack([read_tile(s, xy, _W["step0"], _W["patch"]) for xy in xys])
    st = _W["stain"]
    if st is not None:
        flat = tiles.reshape(-1, _W["patch"], 3)
        tiles = macenko_apply(flat, *st).reshape(tiles.shape)
    return tiles


# ---------------------------------------------------------------- encoder

def build_encoder(name, device, ckpt=None):
    resize = None
    if name == "none":
        return None
    import torch
    import torch.nn as nn
    if name == "resnet50_trunc":
        import torchvision
        weights = None if ckpt else torchvision.models.ResNet50_Weights.IMAGENET1K_V1
        m = torchvision.models.resnet50(weights=weights)
        if ckpt:
            m.load_state_dict(torch.load(ckpt, map_location="cpu"), strict=False)
        m = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3,
                          nn.AdaptiveAvgPool2d(1), nn.Flatten())
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    elif name == "uni":
        # UNI (MahmoodLab/UNI): ViT-L/16, 1024-d, ImageNet norm, 224 px input
        import timm
        if not ckpt:
            raise ValueError("--encoder uni needs --encoder-ckpt <pytorch_model.bin>")
        m = timm.create_model("vit_large_patch16_224", img_size=224, patch_size=16,
                              init_values=1e-5, num_classes=0, dynamic_img_size=True)
        m.load_state_dict(torch.load(ckpt, map_location="cpu"), strict=True)
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        resize = 224
    elif name in ("virchow2", "uni2h"):
        # Virchow2 (paige-ai): CLS + mean patch tokens -> 2560-d. UNI2-h (MahmoodLab): 1536-d.
        # Weights load from the HF cache: set HF_HUB_OFFLINE=1 on compute nodes.
        import timm
        from timm.layers import SwiGLUPacked
        if name == "virchow2":
            base = timm.create_model("hf-hub:paige-ai/Virchow2", pretrained=True,
                                     mlp_layer=SwiGLUPacked, act_layer=nn.SiLU)
            class _Virchow2(nn.Module):
                def __init__(self, b):
                    super().__init__()
                    self.b = b
                def forward(self, x):
                    o = self.b(x)  # B x 261 x 1280; tokens 1-4 are registers
                    return torch.cat([o[:, 0], o[:, 5:].mean(1)], dim=-1)
            m = _Virchow2(base)
        else:
            m = timm.create_model("hf-hub:MahmoodLab/UNI2-h", pretrained=True,
                img_size=224, patch_size=14, depth=24, num_heads=24, init_values=1e-5,
                embed_dim=1536, mlp_ratio=2.66667 * 2, num_classes=0, no_embed_class=True,
                mlp_layer=SwiGLUPacked, act_layer=nn.SiLU, reg_tokens=8, dynamic_img_size=True)
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        resize = 224
    elif name.startswith("timm:"):
        import timm
        m = timm.create_model(name[5:], pretrained=ckpt is None, num_classes=0)
        if ckpt:
            m.load_state_dict(torch.load(ckpt, map_location="cpu"), strict=False)
        cfg = m.pretrained_cfg
        mean, std = cfg.get("mean", (0.485, 0.456, 0.406)), cfg.get("std", (0.229, 0.224, 0.225))
    else:
        raise ValueError(f"unknown encoder {name}")
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA not available, encoding on CPU (slow)")
        device = "cpu"
    m = m.eval().to(device)
    mean = torch.tensor(mean, device=device).view(1, 3, 1, 1)
    std = torch.tensor(std, device=device).view(1, 3, 1, 1)

    @torch.inference_mode()
    def encode(tiles):
        x = torch.from_numpy(tiles).to(device).permute(0, 3, 1, 2).float().div_(255)
        if resize and x.shape[-1] != resize:
            x = torch.nn.functional.interpolate(x, size=(resize, resize), mode="bilinear", antialias=True, align_corners=False)
        x = (x - mean) / std
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
            f = m(x)
        return f.float().cpu().numpy()

    return encode


# ---------------------------------------------------------------- per slide

def find_slides(slide_dir, filenames):
    wanted = set(filenames)
    found = {}
    for p in Path(slide_dir).rglob("*.svs"):
        if p.name in wanted:
            found.setdefault(p.name, p)
    return found


def process_slide(row, path, a, ref, encode, out):
    sid = Path(row.filename).stem          # keep the uuid suffix: barcodes alone are not unique
    h5p = out / "h5_files" / f"{sid}.h5"
    ptp = out / "pt_files" / f"{sid}.pt"
    qc = dict(slide_id=sid, filename=row.filename, patient=row.patient, TumorType=row.TumorType)

    slide = openslide.OpenSlide(str(path))
    mpp0, mpp_src = slide_mpp(slide, a.default_mpp)
    if mpp0 > a.mpp * 1.1:
        raise ValueError(f"scan resolution {mpp0:.3f} mpp is coarser than target {a.mpp}")
    mask, mask_ds, thumb = tissue_mask(slide)
    coords, fracs, step0 = tile_grid(slide, mask, mask_ds, mpp0, a.mpp, a.patch_size, a.tissue_thresh)
    qc.update(mpp=round(mpp0, 4), mpp_source=mpp_src, dims=f"{slide.dimensions[0]}x{slide.dimensions[1]}",
              read_level=slide.get_best_level_for_downsample(step0 / a.patch_size),
              tissue_frac_slide=round(float(mask.mean()), 4), n_tissue_tiles=len(coords))
    if len(coords) == 0:
        raise ValueError("no tissue tiles found")

    rng = np.random.default_rng(a.seed)
    if a.max_patches and len(coords) > a.max_patches:
        keep = np.sort(rng.choice(len(coords), a.max_patches, replace=False))
        coords, fracs = coords[keep], fracs[keep]

    # slide-level Macenko fit from the most tissue-rich sampled tiles
    stain = None
    if a.stain == "macenko":
        cand = np.argsort(-fracs)[: max(a.fit_tiles * 4, a.fit_tiles)]
        pick = rng.choice(cand, min(a.fit_tiles, len(cand)), replace=False)
        sample = np.stack([read_tile(slide, coords[i], step0, a.patch_size) for i in pick])
        try:
            he, maxc = macenko_fit(sample)
            stain = (he, maxc, *ref)
            qc.update(stain_fit="ok", stain_H=json.dumps(np.round(he[:, 0], 4).tolist()),
                      stain_E=json.dumps(np.round(he[:, 1], 4).tolist()),
                      maxC=json.dumps(np.round(maxc, 4).tolist()))
        except (ValueError, np.linalg.LinAlgError) as e:
            qc.update(stain_fit=f"failed: {e}; tiles left unnormalised")
    slide.close()

    # read + normalise tiles in parallel, encode in the main process
    chunk = 32
    chunks = [coords[i:i + chunk] for i in range(0, len(coords), chunk)]
    feats, imgs_ds = [], None
    tmp = h5p.with_suffix(f".h5.{os.getpid()}.tmp")    # per-process: concurrent jobs never share a temp file
    with h5py.File(tmp, "w") as f, mp.get_context("spawn" if encode else "fork").Pool(
            a.workers, _init_worker, (str(path), step0, a.patch_size, stain)) as pool:
        f.create_dataset("coords", data=coords)
        f["coords"].attrs.update(patch_size=a.patch_size, patch_size_level0=step0, target_mpp=a.mpp,
                                 slide_mpp=mpp0, stain=a.stain if stain is not None else "none")
        if a.save_imgs:
            imgs_ds = f.create_dataset("imgs", (len(coords), a.patch_size, a.patch_size, 3), np.uint8,
                                       chunks=(1, a.patch_size, a.patch_size, 3), compression="lzf")
        buf, n_done = [], 0
        for tiles in pool.imap(_read_chunk, chunks):
            if imgs_ds is not None:
                imgs_ds[n_done:n_done + len(tiles)] = tiles
            n_done += len(tiles)
            if encode:
                buf.append(tiles)
                if sum(len(b) for b in buf) >= a.batch_size:
                    feats.append(encode(np.concatenate(buf)))
                    buf = []
        if encode and buf:
            feats.append(encode(np.concatenate(buf)))
        if encode:
            feats = np.concatenate(feats).astype(np.float32)
            f.create_dataset("features", data=feats)
    os.replace(tmp, h5p)
    if encode:
        import torch
        ptmp = ptp.with_suffix(f".pt.{os.getpid()}.tmp")
        torch.save(torch.from_numpy(feats), ptmp)
        os.replace(ptmp, ptp)                          # atomic, like the h5
        qc["feature_dim"] = feats.shape[1]

    save_thumb(thumb, mask_ds, coords, step0, out / "thumbs" / f"{sid}.jpg")
    qc.update(n_tiles=len(coords), h5_path=str(h5p), pt_path=str(ptp) if encode else "", status="ok")
    return qc


def save_thumb(thumb, ds, coords, step0, path):
    t = thumb.copy()
    d = ImageDraw.Draw(t)
    s = step0 / ds
    for x, y in coords:
        d.rectangle([x / ds, y / ds, x / ds + s, y / ds + s], outline=(0, 160, 0))
    t.thumbnail((1024, 1024))
    t.save(path, quality=85)


# ---------------------------------------------------------------- splits

def save_previews(qc, found, a, ref, outdir):
    """Render randomly chosen processed slides at preview resolution, stain-normalised with each
    slide's own fitted Macenko parameters (normalisation is per pixel, so it applies to any scale)."""
    if a.stain != "macenko" or "stain_H" not in qc:
        print("Previews skipped: no stain normalisation in this run")
        return []
    ok = qc[qc["status"].astype(str).str.startswith("ok") & qc["stain_H"].notna()]
    if ok.empty:
        return []
    pick = ok.sample(min(a.preview_n, len(ok)), random_state=a.seed)
    outdir.mkdir(exist_ok=True)
    saved = []
    for r in pick.itertuples(index=False):
        if r.filename not in found:
            continue
        he = np.array([json.loads(r.stain_H), json.loads(r.stain_E)]).T
        maxc = np.array(json.loads(r.maxC))
        with openslide.OpenSlide(str(found[r.filename])) as slide:
            thumb = np.asarray(slide.get_thumbnail((a.preview_size, a.preview_size)).convert("RGB"))
        norm = macenko_apply(thumb, he, maxc, *ref)
        Image.fromarray(norm).save(outdir / f"{r.slide_id}.png")
        gap = np.full((thumb.shape[0], 16, 3), 255, np.uint8)
        Image.fromarray(np.hstack([thumb, gap, norm])).save(outdir / f"{r.slide_id}_before_after.png")
        saved.append(r.slide_id)
    return saved


def patient_folds(bags, k, seed):
    """Patient-level k folds that keep every TCGA tissue source site (TCGA-<site>-...) in ONE fold
    (Howard et al. 2021, Nat Commun) and are approximately stratified by TumorType: sites are placed
    largest first (ties in seeded random order) into the fold that keeps per-type counts closest to 1/k."""
    pts = bags.drop_duplicates("patient")[["patient", "TumorType"]].reset_index(drop=True)
    pts["site"] = pts["patient"].str.split("-").str[1]
    comp = pd.crosstab(pts["site"], pts["TumorType"])
    order = comp.index.to_numpy().copy()
    np.random.default_rng(seed).shuffle(order)
    order = sorted(order, key=lambda s: -int(comp.loc[s].sum()))       # stable: shuffled order breaks ties
    target = comp.sum().to_numpy(float) / k
    load = np.zeros((k, comp.shape[1]))
    site_fold = {}
    for s in order:
        v = comp.loc[s].to_numpy(float)
        cost = [((load[f] + v - target) ** 2).sum() - ((load[f] - target) ** 2).sum() for f in range(k)]
        f = int(np.argmin(cost))
        load[f] += v
        site_fold[s] = f
    return pts.assign(fold=pts["site"].map(site_fold).astype(int)).drop(columns="site")


# ---------------------------------------------------------------- main

def main():
    a = parse_args()
    out = Path(a.outdir).resolve()
    for d in ("h5_files", "pt_files", "thumbs"):
        (out / d).mkdir(parents=True, exist_ok=True)

    m = pd.read_csv(a.matched, sep="\t", dtype=str)
    if a.slide_types.lower() != "all":
        keep = {k.strip().upper() for k in a.slide_types.split(",")}
        m = m[m["slide_kind"].isin(keep)]
    if a.limit:
        m = m.head(a.limit)
    found = find_slides(a.slide_dir, m["filename"])
    print(f"{len(m)} matched slides selected, {len(found)} found under {a.slide_dir}")

    ref = (REF_HE, REF_MAXC)
    if a.reference and a.stain == "macenko":
        ref = macenko_fit(np.asarray(Image.open(a.reference).convert("RGB")))
        print(f"Macenko reference fitted from {a.reference}")

    encode = build_encoder(a.encoder, a.device, a.encoder_ckpt)

    rows = []
    prev_qc = {}
    if (out / "slide_qc.tsv").exists():          # keep QC details of slides skipped on resume
        prev = pd.read_csv(out / "slide_qc.tsv", sep="\t", dtype=str)
        prev_qc = {r["slide_id"]: r.dropna().to_dict() for _, r in prev[prev["status"].str.startswith("ok")].iterrows()}
    for part in sorted(out.glob("slide_qc.*.tsv")):     # per-shard QC written with --no-index
        pp = pd.read_csv(part, sep="\t", dtype=str)
        for _, r in pp[pp["status"].fillna("").str.startswith("ok")].iterrows():
            prev_qc[r["slide_id"]] = {**prev_qc.get(r["slide_id"], {}), **r.dropna().to_dict()}
    for i, row in enumerate(m.itertuples(index=False), 1):
        sid = Path(row.filename).stem
        base = dict(slide_id=sid, filename=row.filename, patient=row.patient, TumorType=row.TumorType)
        h5p = out / "h5_files" / f"{sid}.h5"
        ptp = out / "pt_files" / f"{sid}.pt"
        if row.filename not in found:
            rows.append({**base, "status": "missing file"})
            continue
        if not a.overwrite and h5p.exists() and (encode is None or ptp.exists()):
            with h5py.File(h5p) as f:
                n = len(f["coords"])
            rows.append({**prev_qc.get(sid, {}), **base, "n_tiles": n, "h5_path": str(h5p),
                         "pt_path": str(ptp) if encode else "", "status": "ok (existing)"})
            continue
        t0 = time.time()
        try:
            qc = process_slide(row, found[row.filename], a, ref, encode, out)
            qc["seconds"] = round(time.time() - t0, 1)
            rows.append(qc)
            print(f"[{i}/{len(m)}] {sid}: {qc['n_tiles']} tiles, stain {qc.get('stain_fit', 'off')}, "
                  f"{qc['seconds']}s")
        except Exception as e:
            rows.append({**base, "status": f"error: {e}"})
            print(f"[{i}/{len(m)}] {sid}: ERROR {e}")
            if not isinstance(e, ValueError):
                traceback.print_exc()

    if a.no_index:
        part = out / f"slide_qc.{Path(a.matched).stem}.tsv"
        pd.DataFrame(rows).to_csv(part, sep="\t", index=False)
        n_ok = sum(str(r.get("status", "")).startswith("ok") for r in rows)
        print(f"--no-index: {n_ok}/{len(rows)} slides ok, QC in {part}; slide_qc.tsv / bags.csv / splits.csv "
              "not touched (run once without --no-index to rebuild them)")
        return
    qc = pd.DataFrame(rows)
    for c in ("n_tiles", "n_tissue_tiles", "read_level", "feature_dim"):
        if c in qc:
            qc[c] = pd.to_numeric(qc[c], errors="coerce").round().astype("Int64")
    qc.to_csv(out / "slide_qc.tsv", sep="\t", index=False)

    ok = qc[qc["status"].str.startswith("ok")].copy()
    path_col = "pt_path" if encode else "h5_path"
    bags = ok[["slide_id", "patient", "TumorType", "n_tiles", path_col]].rename(columns={path_col: "bag_path"})
    if a.targets:
        t = pd.read_csv(a.targets, sep="\t")
        tcols = [c for c in t.columns if c not in ("SampleID", "patient", "TumorType")]
        bags = bags.merge(t.drop_duplicates("patient")[["patient"] + tcols], on="patient", how="left")
    if len(bags):
        folds = patient_folds(bags, a.folds, a.seed)
        bags = bags.merge(folds[["patient", "fold"]], on="patient")
        folds.to_csv(out / "splits.csv", index=False)
    bags.to_csv(out / "bags.csv", index=False)

    # --- summary
    print("\n" + "=" * 60)
    print(f"Slides selected:       {len(m)}")
    print(f"Processed OK:          {len(ok)}  ({ok['patient'].nunique()} patients)")
    for s, n in qc.loc[~qc["status"].str.startswith("ok"), "status"].str.split(":").str[0].value_counts().items():
        print(f"    {s:<20}{n}")
    if len(ok):
        nt = pd.to_numeric(ok["n_tiles"])
        print(f"Tiles per slide:       median {nt.median():.0f}, min {nt.min()}, max {nt.max()}, total {nt.sum()}")
        if "stain_fit" in qc:
            print(f"Stain fit failures:    {qc['stain_fit'].astype(str).str.startswith('failed').sum()}")
        print("Slides per cancer type:")
        print(ok["TumorType"].value_counts().to_string())
    if a.preview_n:
        saved = save_previews(qc, found, a, ref, out / "previews")
        print(f"Normalised previews:   {len(saved)} slides -> {out / 'previews'}/")
    print(f"Outputs in {out.resolve()}/  (bags.csv, splits.csv, slide_qc.tsv)")


if __name__ == "__main__":
    main()
