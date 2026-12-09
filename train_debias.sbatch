#!/bin/bash
#SBATCH --job-name=train_debias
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
# Residual (within-type) targets + site-preserved folds.
#   sbatch train_debias.sbatch                          main run   -> abmil_runs/uni_debias
#   sbatch --export=ALL,NULL=1 train_debias.sbatch      null run   -> abmil_runs/uni_debias_null
#   BAGS=... TAG=... override the input bags / run name (e.g. other encoders)
set -eo pipefail
PROJ=/projects/wgs_pipeline_dev
cd $PROJ
module purge || true   # lmod runs 'deactivate' (fails) when submitted from an active venv
module load proxy python311 pytorch-py311-cuda12.1-gcc11/2.2.0
source $PROJ/envs/pt22_cv/bin/activate
nvidia-smi
BAGS=${BAGS:-abmil_data_uni/bags.csv}
TAG=${TAG:-uni_debias}
EXTRA="--save-attention"
if [ "${NULL:-0}" = 1 ]; then EXTRA="--shuffle-within-type"; TAG=${TAG}_null; fi
python 05_train.py --bags $BAGS --outdir abmil_runs/$TAG --target-mode residual --fold-scheme site \
    --fold-seed 0 --no-tensorboard --workers $SLURM_CPUS_PER_TASK $EXTRA
