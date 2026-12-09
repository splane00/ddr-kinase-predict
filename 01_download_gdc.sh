#!/bin/bash
#SBATCH --job-name=gdc_manifest_dl
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=7-00:00:00
#SBATCH --output=/projects/wgs_pipeline_dev/logs/%x_%j.out
#SBATCH --error=/projects/wgs_pipeline_dev/logs/%x_%j.err

PROJ=/projects/wgs_pipeline_dev
echo "=== Job Started: $(date) on $(hostname) ==="

# 1. Load cluster modules (proxy module provides outbound internet)
module purge || true   # lmod runs 'deactivate' (fails) when submitted from an active venv
module load proxy python311 pytorch-py311-cuda12.1-gcc11/2.2.0

# 2. Activate venv with requests
source $PROJ/envs/pt22_cv/bin/activate

# 3. Download WSIs from the manifest into data/ (resumable; re-submit to continue)
mkdir -p $PROJ/data
python $PROJ/scripts/gdc_download.py \
    --manifest $PROJ/gdc_manifest.txt \
    --outdir $PROJ/data \
    --workers $SLURM_CPUS_PER_TASK \
    --token-file $HOME/gdc-user-token.txt \
    --failed-log $PROJ/logs/failed_${SLURM_JOB_ID}.tsv
rc=$?

echo "=== Job Completed: $(date) with exit code $rc ==="
exit $rc
