#!/bin/bash
#SBATCH --job-name=wsi_rppa_abmil
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=gpu102
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=5-00:00:00
#SBATCH --output=/projects/wgs_pipeline_dev/logs/%x_%j.out
#SBATCH --error=/projects/wgs_pipeline_dev/logs/%x_%j.err

set -eo pipefail
PROJ=/projects/wgs_pipeline_dev
cd $PROJ

module purge || true   # lmod runs 'deactivate' (fails) when submitted from an active venv
module load proxy python311 pytorch-py311-cuda12.1-gcc11/2.2.0
source $PROJ/envs/pt22_cv/bin/activate

echo "Node: $(hostname)  GPU: ${CUDA_VISIBLE_DEVICES:-none}"
nvidia-smi
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"

# 1. Match slides to RPPA
python 02_match.py --manifest gdc_manifest.txt --rppa "TCGA-RPPA-pancan-clean (1).txt" \
  --outdir wsi_rppa_match --slide-types DX

# 2. Normalize + extract features (slides already in data/)
python 03_normalize.py --matched wsi_rppa_match/matched_slides.tsv --slide-dir data \
  --targets wsi_rppa_match/pathway_scores_per_patient.tsv --slide-types DX \
  --outdir abmil_data --device cuda --workers $SLURM_CPUS_PER_TASK

# 3. QC (job stops here if it fails)
python 04_qc_sample.py --data abmil_data --matched wsi_rppa_match/matched_slides.tsv --smoke-test

# 4. Train
python 05_train.py --bags abmil_data/bags.csv --outdir abmil_runs/pathways --save-attention \
  --no-tensorboard --device cuda --workers $SLURM_CPUS_PER_TASK
