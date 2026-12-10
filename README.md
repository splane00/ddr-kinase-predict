# Deep Learning Prediction of DNA Damage Response Protein Signaling from H&E Histopathology
[Preprint](https://www.biorxiv.org/content/10.64898/2026.11.17.766760v1)   
**Author:** Samantha Lane (M.S. Bioinformatics, Johns Hopkins University)  
**Advisor:** Dr. Ying Zou (Department of Pathology, Johns Hopkins School of Medicine)

## Overview
Weakly supervised gated Attention-Based Multiple Instance Learning (ABMIL) pipeline predicting continuous Reverse-Phase Protein Array (RPPA) pathway activity scores—including a composite `DNA_damage` score—directly from routine H&E whole-slide images (WSIs) across five TCGA pan-gynecologic and breast cancer cohorts (`BRCA`, `UCEC`, `CESC`, `OV`, `UCS`; 1,527 patients, 1,673 diagnostic slides, ~20.4M tiles).

## Key Results
* **Cohort:** 1,527 matched TCGA patients (`BRCA`: 858, `UCEC`: 403, `CESC`: 146, `OV`: 72, `UCS`: 48) tiled at $0.5\ \mu\text{m/px}$ ($256 \times 256\text{ px}$) with Macenko stain normalization.
* **Pathway Prediction:** Under 5-fold, cancer-type-stratified, tissue-source-site-grouped cross-validation, predicted `DNA_damage` achieved pooled out-of-fold Spearman $\rho = 0.43$ for both **UNI2-h** and **Virchow2**, outperforming the cancer-type-mean baseline ($\rho = 0.31$, $\Delta\rho = +0.13$) with within-type $\rho = 0.29\text{–}0.30$.
* **Robustness:** Signal persisted under site-held-out folds with cancer-type-residualized targets (within-type $\rho = 0.26$) and collapsed under within-type target permutation ($\rho \le 0.00$).
* **Morphometric Interpretability:** Top-10 attention tiles showed higher tumor fraction ($+1.8\text{ SD}$), larger tumor nuclear area ($+1.0\text{ to }+1.3\text{ SD}$), and lower lymphocyte fraction ($-0.6\text{ SD}$) than bottom-10 tiles ($13/14$ HoVer-Net features $q < 0.05$), agreeing with Integrated Gradients attribution (median per-slide $\rho \approx 0.70$).

## Repository Structure
| File / Script | Description |
| :--- | :--- |
| `01_download_gdc.sh` | Downloads diagnostic FFPE H&E WSIs from NCI GDC (`gdc_manifest.txt`, `data_manifest.txt`). |
| `02_match.py` | Joins diagnostic WSIs with TCGA Level 4 RPPA profiles (`TCGA-RPPA-pancan-clean`) by patient and specimen type. |
| `03_normalize.py` / `.sbatch` | Tissue segmentation (Otsu), $0.5\ \mu\text{m/px}$ tiling, and Macenko stain normalization. |
| `04_qc_sample.py` | Quality control across slide resolution, bag completeness, stain vectors, and tile counts. |
| `uni_extract.sbatch` / `fm_extract.sbatch` | Extracts and caches tile embeddings using frozen pathology foundation models (`UNI`, `UNI2-h`, `Virchow2`). |
| `05_train.py` / `.sbatch`, `fm_train.sbatch` | Trains the multi-task gated ABMIL regression model ($512 \rightarrow 256 \rightarrow 6$) under 5-fold site-grouped CV. |
| `train_uni.sbatch`, `train_debias.sbatch`, `fm_train_null.sbatch` | Runs initial UNI baseline, site-held-out residualized target robustness checks, and within-type permutation nulls. |
| `06_metrics.py` | Computes pooled, baseline, and within-type Spearman $\rho$, $R^2$, MSE, and bootstrap 95% CIs. |
| `07_aim2_explain.py` / `07_aim2_submit.sh` | Generates attention rank maps, Integrated Gradients attributions, and HoVer-Net morphometric comparisons. |
| `07_fix_coords.py` | Repairs tile coordinates in `.h5` feature files using deterministic tiling verification. |
| `run_pipeline.sbatch` | End-to-end Slurm orchestration script. |

## Usage
All jobs run via Slurm from `/projects/wgs_pipeline_dev` using three environments (`pt22_cv` venv for preprocessing/training, `pathfm` conda env for UNI2-h/Virchow2 extraction and interpretability, and `hovernet` conda env for PanNuke nuclear segmentation):

```bash
# 1. Download slides & run initial preprocessing/QC
sbatch 01_download_gdc.sh
sbatch run_pipeline.sbatch

# 2. Extract foundation model tile embeddings (array jobs)
sbatch --array=0-3 --export=ALL,ENCODER=uni2h fm_extract.sbatch
sbatch --array=0-3 --export=ALL,ENCODER=virchow2 fm_extract.sbatch

# 3. Train 5-fold site-grouped ABMIL models & null controls
sbatch --export=ALL,ENCODER=uni2h fm_train.sbatch
sbatch --export=ALL,ENCODER=virchow2 fm_train.sbatch
sbatch --export=ALL,ENCODER=uni2h fm_train_null.sbatch

# 4. Run interpretability & HoVer-Net morphometrics
bash 07_aim2_submit.sh abmil_runs/uni2h_11-3-26

