#!/bin/bash
#SBATCH --job-name=normalize_dx
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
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
python 03_normalize.py --matched wsi_rppa_match/matched_slides.tsv --slide-dir data --targets wsi_rppa_match/pathway_scores_per_patient.tsv --slide-types DX --device cuda --workers $SLURM_CPUS_PER_TASK
