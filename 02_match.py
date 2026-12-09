#!/usr/bin/env python3
"""
Match GDC manifest whole-slide images (.svs) to TCGA RPPA (level 4, pan-can) samples.

Inputs
  --manifest   One or more GDC manifest files (tab-separated: id, filename, md5, size, state).
               A plain list of filenames (one per line) also works.
  --rppa       TCGA RPPA pan-can level 4 matrix (SampleID, TumorType, <proteins...>).

Matching
  Slides and RPPA samples are joined on the TCGA patient barcode (TCGA-XX-XXXX) with --level patient.
  --level sample (default) joins on the sample barcode (TCGA-XX-XXXX-01) so a primary-tumour slide
  is only paired with primary-tumour RPPA, metastasis with metastasis, etc.

Outputs (written to --outdir)
  matched_slides.tsv              one row per matched slide, with RPPA SampleID and TumorType
  unmatched_slides.tsv            slides with no RPPA partner, plus the reason
  rppa_without_slides.tsv         RPPA samples whose patient has no slide in the manifest
  cancer_type_summary.tsv         per-TumorType counts and match rates
  phosphosite_stats_overall.tsv   mean/sd/median of every phospho-protein in the matched cohort
  phosphosite_means_by_type.tsv   mean phospho-protein level per TumorType (matched cohort)
  pathway_scores_per_patient.tsv  kinase-pathway activity scores per matched patient
  pathway_scores_by_type.tsv      mean pathway scores per TumorType (matched cohort)
  summary.txt                     the printed report
"""
import argparse
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# TCGA barcode inside a slide filename, e.g.
# TCGA-OR-A5J2-01Z-00-DX1.<uuid>.svs  ->  patient, sample type, vial, portion, slide id
BARCODE_RE = re.compile(
    r"(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})"           # patient
    r"(?:-(\d{2})([A-Z])?)?"                     # sample type + vial
    r"(?:-(\d{2})[A-Z]?)?"                       # portion
    r"(?:-((?:DX|TS|BS|MS)[A-Z0-9]*))?",         # slide
    re.IGNORECASE,
)

SAMPLE_TYPES = {
    "01": "Primary Tumor", "02": "Recurrent Tumor", "03": "Primary Blood Cancer",
    "05": "Additional New Primary", "06": "Metastatic", "07": "Additional Metastatic",
    "10": "Blood Normal", "11": "Solid Tissue Normal",
}

SLIDE_KIND = {"DX": "diagnostic (FFPE)", "TS": "top frozen", "BS": "bottom frozen", "MS": "middle frozen"}

# Kinase-signalling pathway scores, following the TCGA pan-can RPPA pathway definitions
# (Akbani et al. 2014, Nat Commun 5:3887). Members prefixed "-" count negatively.
PATHWAYS = {
    "PI3K_AKT": ["AKT_pS473", "AKT_pT308", "GSK3ALPHABETA_pS21S9", "GSK3_pS9", "PRAS40_pT246",
                 "TUBERIN_pT1462", "P27_pT157", "P27_pT198", "-INPP4B", "-PTEN"],
    "RAS_MAPK": ["ARAF_pS299", "CJUN_pS73", "CRAF_pS338", "JNK_pT183Y185", "MAPK_pT202Y204",
                 "MEK1_pS217S221", "P38_pT180Y182", "P90RSK_pT359S363", "SHC_pY317"],
    "RTK": ["EGFR_pY1068", "EGFR_pY1173", "HER2_pY1248", "HER3_pY1298", "SHC_pY317",
            "SRC_pY416", "SRC_pY527"],
    "TSC_mTOR": ["X4EBP1_pS65", "X4EBP1_pT37T46", "X4EBP1_pT70", "MTOR_pS2448",
                 "P70S6K_pT389", "S6_pS235S236", "S6_pS240S244"],
    "DNA_damage": ["X53BP1", "BRCA2", "ATM", "CHK1_pS345", "CHK2_pT68", "KU80", "MRE11",
                   "P53", "RAD50", "RAD51", "XRCC1"],
    "Cell_cycle": ["CDK1", "CYCLINB1", "CYCLINE2", "P27_pT157", "P27_pT198", "PCNA", "FOXM1"],
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", nargs="+", required=True, help="GDC manifest file(s)")
    p.add_argument("--rppa", required=True, help="TCGA RPPA pan-can level 4 file")
    p.add_argument("--outdir", default="wsi_rppa_match", help="output directory")
    p.add_argument("--level", choices=["patient", "sample"], default="sample",
                   help="join on patient+sample type (default: slide and RPPA from the same specimen type) "
                        "or on the patient barcode only")
    p.add_argument("--slide-types", default="all",
                   help="comma list of slide kinds to keep, e.g. DX or DX,TS (default: all)")
    p.add_argument("--min-member-frac", type=float, default=0.5,
                   help="pathway score is NaN for a sample with fewer than this fraction of the "
                        "pathway's member proteins measured (avoids scores built from different proteins)")
    p.add_argument("--top", type=int, default=15, help="rows to show in printed top-N tables")
    return p.parse_args()


# ---------------------------------------------------------------- loading

def read_manifest(paths):
    frames = []
    for path in paths:
        with open(path) as fh:
            first = fh.readline()
        if "filename" in first.lower().split("\t"):
            df = pd.read_csv(path, sep="\t", dtype=str)
            df.columns = [c.strip().lower() for c in df.columns]
        else:
            df = pd.read_csv(path, sep="\t", header=None, dtype=str, usecols=[0], names=["filename"])
        if "id" not in df.columns:
            df["id"] = pd.NA
        df["manifest"] = Path(path).name
        frames.append(df[["id", "filename", "manifest"] + [c for c in ("size",) if c in df.columns]])
    m = pd.concat(frames, ignore_index=True)
    m["filename"] = m["filename"].str.strip()
    n_before = len(m)
    m = m.drop_duplicates(subset=["filename"])
    m.attrs["n_duplicate_rows"] = n_before - len(m)
    return m


def parse_barcode(filename):
    hit = BARCODE_RE.search(filename)
    if not hit:
        return dict(patient=None, sample_type=None, slide_id=None)
    patient, stype, _vial, _portion, slide = hit.groups()
    return dict(patient=patient.upper(),
                sample_type=stype,
                slide_id=slide.upper() if slide else None)


def read_rppa(path):
    r = pd.read_csv(path, sep="\t")
    ids = pd.DataFrame({"patient": r["SampleID"].str[:12].str.upper(),
                        "sample_type": r["SampleID"].str[13:15]})
    ids["sample"] = ids["patient"] + "-" + ids["sample_type"]
    return pd.concat([r, ids], axis=1)


def one_profile_per_patient(rppa):
    """Collapse to one RPPA profile per patient (prefer primary tumour 01, then lowest code)."""
    r = rppa.sort_values(["patient", "sample_type", "SampleID"])
    return r.drop_duplicates("patient", keep="first")


# ---------------------------------------------------------------- stats helpers

def pathway_scores(samples, reference, proteins, min_frac=0.0):
    """Signed mean of per-protein z-scores; z uses the mean/sd of `reference` (one profile per patient)."""
    z = (samples[proteins] - reference[proteins].mean()) / reference[proteins].std()
    out, used = {}, {}
    for name, members in PATHWAYS.items():
        cols, signs = [], []
        for m in members:
            sign = -1 if m.startswith("-") else 1
            m = m.lstrip("-")
            if m in z.columns:
                cols.append(m)
                signs.append(sign)
        if not cols:
            continue
        zz = z[cols] * np.array(signs)
        enough = zz.notna().sum(axis=1) >= max(1, math.ceil(min_frac * len(cols)))
        out[name] = zz.mean(axis=1, skipna=True).where(enough)
        used[name] = len(cols)
    return pd.DataFrame(out, index=samples.index), used


def fmt_table(df, top=None):
    if top is not None:
        df = df.head(top)
    return df.to_string(float_format=lambda v: f"{v:.3f}")


# ---------------------------------------------------------------- main

def main():
    a = parse_args()
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    lines = []

    def say(s=""):
        print(s)
        lines.append(s)

    # --- manifest
    man = read_manifest(a.manifest)
    man = pd.concat([man, man["filename"].apply(parse_barcode).apply(pd.Series)], axis=1)
    man["is_svs"] = man["filename"].str.lower().str.endswith(".svs")
    man["slide_kind"] = man["slide_id"].str[:2]
    man["sample"] = np.where(man["sample_type"].notna(), man["patient"] + "-" + man["sample_type"].fillna(""), None)

    n_total = len(man)
    non_svs = man[~man["is_svs"]]
    man = man[man["is_svs"]].copy()
    if a.slide_types.lower() != "all":
        keep = {k.strip().upper() for k in a.slide_types.split(",")}
        dropped_kind = man[~man["slide_kind"].isin(keep)]
        man = man[man["slide_kind"].isin(keep)].copy()
    else:
        dropped_kind = man.iloc[0:0]

    # --- RPPA
    rppa = read_rppa(a.rppa)
    proteins = [c for c in rppa.columns if c not in ("SampleID", "TumorType", "patient", "sample_type", "sample")]
    phospho = [c for c in proteins if re.search(r"_p[STY]\d", c)]
    rppa_pp = one_profile_per_patient(rppa)

    # --- match
    key = "patient" if a.level == "patient" else "sample"
    rppa_keyed = rppa.sort_values(["patient", "sample_type", "SampleID"]).drop_duplicates(key)
    lookup = rppa_keyed.set_index(key)[["SampleID", "TumorType"]]
    man = man.join(lookup, on=key)
    man["matched"] = man["SampleID"].notna()

    matched = man[man["matched"]].copy()
    unmatched = man[~man["matched"]].copy()
    rppa_patients = set(rppa["patient"])
    unmatched["reason"] = np.select(
        [unmatched["patient"].isna(),
         unmatched["patient"].isin(rppa_patients)],
        ["no TCGA barcode in filename",
         "patient has RPPA, but for a different sample type"],
        default="patient not in RPPA data",
    )
    # attach the RPPA tumour type to "different sample type" rows so they are easy to recover
    unmatched = unmatched.join(rppa_pp.set_index("patient")["TumorType"].rename("rppa_TumorType"), on="patient")

    matched_patients = set(matched["patient"])
    rppa_no_slide = rppa[~rppa["patient"].isin(set(man["patient"].dropna()))]

    # --- write slide tables
    slide_cols = ["id", "filename", "manifest", "patient", "sample", "sample_type", "slide_id", "slide_kind"]
    matched[slide_cols + ["SampleID", "TumorType"]].sort_values(["TumorType", "filename"]) \
        .to_csv(out / "matched_slides.tsv", sep="\t", index=False)
    unmatched[slide_cols + ["reason", "rppa_TumorType"]].sort_values(["reason", "filename"]) \
        .to_csv(out / "unmatched_slides.tsv", sep="\t", index=False)
    rppa_no_slide[["SampleID", "TumorType", "patient", "sample_type"]] \
        .to_csv(out / "rppa_without_slides.tsv", sep="\t", index=False)

    # ================================================================ report
    say("=" * 72)
    say("GDC WSI  <->  TCGA RPPA level 4 matching report")
    say("=" * 72)
    say(f"Manifest file(s):      {', '.join(a.manifest)}")
    say(f"RPPA file:             {a.rppa}")
    say(f"Match level:           {a.level}")
    say(f"Slide kinds kept:      {a.slide_types}")
    say()
    say("--- Manifest")
    say(f"Entries:               {n_total}  (duplicate filenames dropped: {man.attrs.get('n_duplicate_rows', 0)})")
    say(f"Non-.svs entries:      {len(non_svs)}")
    if len(dropped_kind):
        say(f"Excluded slide kinds:  {len(dropped_kind)}")
    say(f".svs slides analysed:  {len(man)}")
    say(f"Unique patients:       {man['patient'].nunique()}")
    kinds = man["slide_kind"].fillna("unknown").map(lambda k: f"{k} ({SLIDE_KIND.get(k, '?')})")
    for k, n in kinds.value_counts().items():
        say(f"    {k:<28}{n}")
    say()
    say("--- RPPA")
    say(f"Samples:               {len(rppa)}")
    say(f"Unique patients:       {rppa['patient'].nunique()}  "
        f"({len(rppa) - rppa['patient'].nunique()} patients have >1 RPPA sample)")
    say(f"Proteins:              {len(proteins)}  (phospho-specific: {len(phospho)})")
    say(f"Cancer types:          {rppa['TumorType'].nunique()}  (note: CORE = COAD + READ)")
    for st, n in rppa["sample_type"].value_counts().items():
        say(f"    {st} {SAMPLE_TYPES.get(st, '?'):<24}{n}")
    say()
    say("--- Matching (sample size)")
    say(f"Matched slides:        {len(matched)} / {len(man)}  ({len(matched) / max(len(man), 1):.1%})")
    say(f"Matched patients:      {len(matched_patients)}  "
        f"({len(matched_patients) / max(man['patient'].nunique(), 1):.1%} of slide patients, "
        f"{len(matched_patients) / rppa['patient'].nunique():.1%} of RPPA patients)")
    if len(matched):
        spp = matched.groupby("patient").size()
        say(f"Slides per matched patient: mean {spp.mean():.2f}, median {spp.median():.0f}, max {spp.max()}")
        dx = matched[matched["slide_kind"] == "DX"]["patient"].nunique()
        say(f"Matched patients with >=1 diagnostic (DX) slide: {dx}")
        mism = matched[matched["sample_type"] != matched["SampleID"].str[13:15]]
        if a.level == "patient" and len(mism):
            say(f"Slides whose sample type differs from the paired RPPA sample: {len(mism)} "
                f"(use --level sample to exclude)")
    say()
    say("--- Unmatched WSIs")
    say(f"Unmatched slides:      {len(unmatched)}  (patients: {unmatched['patient'].nunique()})")
    for reason, n in unmatched["reason"].value_counts().items():
        say(f"    {reason:<52}{n}")
    if len(unmatched):
        say("  First unmatched files (full list in unmatched_slides.tsv):")
        for f in unmatched["filename"].head(a.top):
            say(f"    {f}")
    say(f"RPPA samples with no slide in manifest: {len(rppa_no_slide)} "
        f"(patients: {rppa_no_slide['patient'].nunique()})")
    say()

    # --- per cancer type
    ct = pd.DataFrame({
        "rppa_patients": rppa.groupby("TumorType")["patient"].nunique(),
        "matched_patients": matched.groupby("TumorType")["patient"].nunique(),
        "matched_slides": matched.groupby("TumorType").size(),
        "matched_DX_slides": matched[matched["slide_kind"] == "DX"].groupby("TumorType").size(),
    }).fillna(0).astype(int)
    ct["pct_rppa_patients_matched"] = (100 * ct["matched_patients"] / ct["rppa_patients"]).round(1)
    ct = ct.sort_values(["matched_patients", "rppa_patients"], ascending=False)
    total = ct.drop(columns="pct_rppa_patients_matched").sum()
    total["pct_rppa_patients_matched"] = round(100 * total["matched_patients"] / total["rppa_patients"], 1)
    ct = pd.concat([ct, total.to_frame("TOTAL").T.astype(ct.dtypes)])
    ct.to_csv(out / "cancer_type_summary.tsv", sep="\t")
    say("--- Cancer types (matched cohort)")
    say(ct.to_string())
    say()

    if not len(matched):
        say("No matches: skipping protein / kinase statistics.")
        (out / "summary.txt").write_text("\n".join(lines) + "\n")
        return

    # --- protein / kinase statistics on one RPPA profile per matched patient
    cohort = rppa_pp[rppa_pp["patient"].isin(matched_patients)].copy()
    if a.level == "sample":
        # use the RPPA sample actually paired to the slides
        cohort = rppa[rppa["SampleID"].isin(set(matched["SampleID"]))] \
            .sort_values(["patient", "sample_type"]).drop_duplicates("patient")

    st = pd.DataFrame({
        "n": cohort[phospho].notna().sum(),
        "mean": cohort[phospho].mean(),
        "sd": cohort[phospho].std(),
        "median": cohort[phospho].median(),
        "mean_all_rppa": rppa_pp[phospho].mean(),
    })
    st["matched_minus_all"] = st["mean"] - st["mean_all_rppa"]
    st = st.sort_values("mean", ascending=False)
    st.to_csv(out / "phosphosite_stats_overall.tsv", sep="\t")
    cohort.groupby("TumorType")[phospho].mean().T \
        .to_csv(out / "phosphosite_means_by_type.tsv", sep="\t")

    say(f"--- Phospho-protein levels, matched cohort (n = {len(cohort)} patients, "
        f"{len(phospho)} phospho-sites; RPPA level 4 = log2, median-centred, batch-corrected)")
    say("Highest mean:")
    say(fmt_table(st[["n", "mean", "sd", "median"]], a.top))
    say("Lowest mean:")
    say(fmt_table(st[["n", "mean", "sd", "median"]].iloc[::-1], a.top))
    say()

    # --- pathway activity scores
    scores, used = pathway_scores(rppa.set_index("SampleID"), rppa_pp, proteins, a.min_member_frac)
    coh_scores = scores.loc[cohort["SampleID"]]
    coh_scores.insert(0, "TumorType", cohort.set_index("SampleID")["TumorType"])
    coh_scores.insert(0, "patient", cohort.set_index("SampleID")["patient"])
    coh_scores.to_csv(out / "pathway_scores_per_patient.tsv", sep="\t")
    by_type = coh_scores.groupby("TumorType")[list(used)].mean()
    by_type.insert(0, "n_patients", coh_scores.groupby("TumorType").size())
    by_type = by_type.sort_values("n_patients", ascending=False)
    by_type.to_csv(out / "pathway_scores_by_type.tsv", sep="\t")

    say("--- Kinase / signalling pathway activity scores")
    say("Score = signed mean of protein z-scores (z over all RPPA patients); 0 = pan-cancer average.")
    say("Members per pathway present in data: " + ", ".join(f"{k}={v}" for k, v in used.items()))
    overall = coh_scores[list(used)].agg(["mean", "std", "median"]).T
    say(fmt_table(overall))
    say("Mean score by cancer type:")
    say(fmt_table(by_type))
    say()
    say(f"Outputs written to {out.resolve()}/")
    (out / "summary.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    sys.exit(main())
