#!/bin/bash
#SBATCH --job-name=train_uni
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
set -eo pipefail
PROJ=/projects/wgs_pipeline_dev
cd $PROJ
module purge || true   # lmod runs 'deactivate' (fails) when submitted from an active venv
module load proxy python311 pytorch-py311-cuda12.1-gcc11/2.2.0
source $PROJ/envs/pt22_cv/bin/activate
nvidia-smi
python 05_train.py --bags abmil_data_uni/bags.csv --outdir abmil_runs/uni_pathways --save-attention --no-tensorboard --workers $SLURM_CPUS_PER_TASK
