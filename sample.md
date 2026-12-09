# Pan-Gyn WSI–RPPA Matched Cohort and DDR Kinase Markers

Oct 23, 2026 · @Sami

## Overview

The manifest is entirely pan-gynecologic (BRCA, CESC, OV, UCEC, UCS), and it lines up with the pan-gyn subset of the RPPA file almost perfectly: 1,988 of the 1,989 pan-gyn RPPA tumor samples have at least one slide. The main cohort limits come from slide type, especially in ovarian, and from which DDR antibodies are on the array.

## The manifest

The manifest has 6,950 files. Only 6,722 are SVS slides (3.65 TB). The other 228 are unrelated GDC files: MAFs, VCFs, clinical/biospecimen .txt files, SNP6 CEL files, IDATs, fusion TSVs, and 22 BAMs. Those BAMs alone are about 1.22 TB, so filter them out before running gdc-client.

The 6,722 slides are 2,176 diagnostic FFPE slides (DX) and 4,546 frozen-section slides (3,028 TS, 1,427 BS, 91 MS). By sample type, 6,044 come from primary tumors (01), 630 from solid tissue normal (11), 38 from recurrent tumors (02), and 10 from metastases (06).

Forty-seven slides from 26 patients belong to tissue-source sites that don't appear in the RPPA file, so they couldn't be assigned a project. None of them have RPPA data.

## Matched cohort

1,540 patients have both RPPA and at least one DX slide, about 2.1 TB to download. Slides were matched to RPPA samples on the 15-character sample barcode (e.g. TCGA-XX-XXXX-01A). For Attention-MIL, DX slides only is the most likely choice, so the last two columns are the practical cohort.

| Project | SVS slides | Patients | Size (TB) | DX | Frozen | Normal (11) | RPPA samples | DX slides matched | DX samples matched |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BRCA | 3,106 | 1,096 | 1.63 | 1,129 | 1,977 | 399 | 892 | 928 | 869 |
| CESC | 585 | 299 | 0.30 | 271 | 314 | 8 | 173 | 152 | 146 |
| OV | 1,481 | 590 | 0.47 | 107 | 1,374 | 163 | 436 | 73 | 72 |
| UCEC | 1,352 | 545 | 1.05 | 562 | 790 | 42 | 440 | 452 | 405 |
| UCS | 151 | 56 | 0.16 | 89 | 62 | 6 | 48 | 80 | 48 |
| **Total** | **6,722** | **2,612** | **3.65** | **2,176** | **4,546** | **630** | **1,989** | **1,685** | **1,540** |

Totals include the 47 unassigned slides. Most matched patients (1,433) have exactly one DX slide, and 107 have two to eight. With multiple slides per patient, either pool patches across slides into one bag per patient or treat each slide as its own bag. Either way, keep the train/test split at the patient level.

**Ovarian is the weak point.** 364 of the 436 OV RPPA samples have no DX slide, which leaves only 72 OV patients in a DX-only cohort. OV does have 1,374 frozen slides. Options to keep ovarian represented:

1. Add frozen slides for OV only, accepting the domain shift.
2. Train on all slide types with slide type as a covariate.
3. Treat OV as a small external test group.

## Kinase and DDR markers

ATR and ATM activity can only be inferred through their CHK1 and CHK2 phospho-sites, since the 198-antibody array has no ATR, DNA-PKcs, WEE1, or γH2AX antibodies. The DDR-relevant antibodies are:

- **Kinase activity readouts:** CHK2\_pT68 (the ATM target site) and CHK1\_pS345 (the ATR target site)
- **Total kinases:** ATM, CHK1, CHK2, CDK1
- **Repair and checkpoint proteins:** 53BP1, RAD51, RAD50, MRE11, KU80, XRCC1, BRCA2, ERCC1, MSH2, MSH6, PCNA, p53, PARP1

Within the 1,540 matched samples, all of these markers are fully populated except two. PARP1 is missing for 1,419 samples and absent entirely in CESC and UCS, so it isn't usable as a target. BRCA2 is missing for 44 samples.

Phospho levels track their total proteins only weakly, so the phospho signal carries information beyond protein abundance:

| Pair | Correlation (r) |
| --- | --- |
| CHK1 vs CHK1\_pS345 | 0.33 |
| CHK2 vs CHK2\_pT68 | 0.20 |
| ATM vs CHK2\_pT68 | −0.02 |

That supports using the phospho-sites, or phospho adjusted for total protein, as the activity labels rather than total-protein levels.

Some markers differ visibly by cancer type. Mean RAD51 is about −1.1 in BRCA, OV, and UCEC versus about 0 in CESC and UCS, and CHK2\_pT68 is lowest in BRCA and UCEC. A pooled pan-gyn model could partly learn cancer type instead of kinase activity, so check performance within each cancer type or train against labels standardized within each type.

## Methods caveats

- RPPA values are already normalized relative units, not absolute abundance. No renormalization was applied.
- The slide and the RPPA lysate come from the same sample but not necessarily the same tissue portion. This is a source of label noise inherent to TCGA image-to-proteomics work.
