#!/bin/bash
#SBATCH --job-name=fm_extract
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=gpu102
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=3-00:00:00
#SBATCH --output=/projects/wgs_pipeline_dev/logs/%x_%A_%a.out
#SBATCH --error=/projects/wgs_pipeline_dev/logs/%x_%A_%a.err
# Virchow2 / UNI2-h feature extraction (same tiling + stain settings as uni_extract.sbatch).
# Usage: sbatch --export=ALL,ENCODER=virchow2 fm_extract.sbatch          (all slides)
#        sbatch --export=ALL,ENCODER=uni2h,MATCHED=wsi_rppa_match/pilot10.tsv fm_extract.sbatch
#        add --array=0-3 to run the uni_shards in parallel
set -eo pipefail
PROJ=/projects/wgs_pipeline_dev
cd $PROJ
: "${ENCODER:?set ENCODER=virchow2 or uni2h}"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate pathfm
export HF_HUB_OFFLINE=1
nvidia-smi -L
if [ -n "$SLURM_ARRAY_TASK_ID" ]; then
  MATCHED=wsi_rppa_match/uni_shards/shard_${SLURM_ARRAY_TASK_ID}.tsv; PREVIEW=0; NOINDEX=--no-index
else
  MATCHED=${MATCHED:-wsi_rppa_match/matched_slides.tsv}; PREVIEW=${PREVIEW:-0}; NOINDEX=
fi
echo "encoder: $ENCODER  matched file: $MATCHED"
python3 03_normalize.py --matched $MATCHED --slide-dir data \
  --targets wsi_rppa_match/pathway_scores_per_patient.tsv --slide-types DX \
  --outdir abmil_data_${ENCODER} --encoder $ENCODER \
  --device cuda --workers $SLURM_CPUS_PER_TASK --preview-n $PREVIEW $NOINDEX
