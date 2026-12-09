#!/bin/bash
#SBATCH --job-name=uni_extract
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
# UNI feature extraction. Submit as an array (--array=0-3) to process shards in parallel;
# submit without --array to run over all slides (skips finished ones and rebuilds bags.csv/splits.csv/slide_qc.tsv).
set -eo pipefail
PROJ=/projects/wgs_pipeline_dev
cd $PROJ
module purge || true   # lmod runs 'deactivate' (fails) when submitted from an active venv
module load proxy python311 pytorch-py311-cuda12.1-gcc11/2.2.0
source $PROJ/envs/pt22_cv/bin/activate
nvidia-smi -L
if [ -n "$SLURM_ARRAY_TASK_ID" ]; then
  MATCHED=wsi_rppa_match/uni_shards/shard_${SLURM_ARRAY_TASK_ID}.tsv; PREVIEW=0; NOINDEX=--no-index
else
  MATCHED=wsi_rppa_match/matched_slides.tsv; PREVIEW=10; NOINDEX=
fi
echo "matched file: $MATCHED"
python 03_normalize.py --matched $MATCHED --slide-dir data \
  --targets wsi_rppa_match/pathway_scores_per_patient.tsv --slide-types DX \
  --outdir abmil_data_uni --encoder uni --encoder-ckpt encoders/uni/pytorch_model.bin \
  --device cuda --workers $SLURM_CPUS_PER_TASK --preview-n $PREVIEW $NOINDEX
