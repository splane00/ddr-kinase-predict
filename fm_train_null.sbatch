#!/bin/bash
#SBATCH --job-name=fm_train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=gpu102
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=/projects/wgs_pipeline_dev/logs/%x_%j.out
#SBATCH --error=/projects/wgs_pipeline_dev/logs/%x_%j.err
# Train ABMIL on Virchow2 / UNI2-h features with the SAME env, settings and patient folds as train_uni.sbatch.
# NULL CONTROL copy of fm_train.sbatch (targets shuffled within TumorType)
# Usage: sbatch --export=ALL,ENCODER=virchow2 --job-name=fm_train_null fm_train_null.sbatch
set -eo pipefail
PROJ=/projects/wgs_pipeline_dev
cd $PROJ
: "${ENCODER:?set ENCODER=virchow2 or uni2h}"
module purge || true   # lmod runs 'deactivate' (fails) when submitted from an active venv
module load proxy python311 pytorch-py311-cuda12.1-gcc11/2.2.0
source $PROJ/envs/pt22_cv/bin/activate
nvidia-smi -L
D=abmil_data_${ENCODER}
# copy the UNI patient folds (site-preserving since the audit fix = abmil_runs/uni_debias/site_folds.csv)
# onto the new bags so the CV splits are identical
python - << PY
import pandas as pd
b = pd.read_csv("$D/bags.csv"); u = pd.read_csv("abmil_data_uni/bags.csv")
f = u.drop_duplicates("patient").set_index("patient")["fold"]
miss = ~b["patient"].isin(f.index)
print(f"{len(b)} slides, {b.patient.nunique()} patients; {miss.sum()} slides not in UNI v1 folds (dropped)")
b = b[~miss].copy(); b["fold"] = b["patient"].map(f).astype(int)
b.to_csv("$D/bags_unifolds.csv", index=False)
PY
python 05_train.py --bags $D/bags_unifolds.csv --outdir abmil_runs/${ENCODER}_pathways_null --shuffle-within-type --save-attention --no-tensorboard --workers $SLURM_CPUS_PER_TASK
