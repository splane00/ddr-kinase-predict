#!/bin/bash
# Submit the full Aim 2 explainability pipeline (07_aim2_explain.py) as 4 chained Slurm jobs.
# Usage: bash 07_aim2_submit.sh [RUN_DIR]      (default: abmil_runs/11-2-26 = UNI v1)
# Outputs: <RUN_DIR>/aim2/{select,heatmaps,tiles,hovernet,features,stats}; logs/aim2_*.out
set -euo pipefail
PROJ=/projects/wgs_pipeline_dev; cd $PROJ
RUN=${1:-abmil_runs/11-2-26}
HV_DIR=$HOME/hover_net
HV_CKPT=$(ls $HV_DIR/checkpoints/*pannuke*.tar 2>/dev/null | head -1 || true)
HV_PY=$HOME/miniconda3/envs/hovernet/bin/python
[ -f "$RUN/config.json" ] || { echo "no $RUN/config.json"; exit 1; }
[ -n "$HV_CKPT" ] || { echo "HoVer-Net PanNuke checkpoint missing in $HV_DIR/checkpoints/"; exit 1; }
[ -x "$HV_PY" ] || { echo "hovernet conda env missing"; exit 1; }
ENV='unset PYTHONNOUSERSITE; source ~/miniconda3/etc/profile.d/conda.sh && conda activate pathfm && cd /projects/wgs_pipeline_dev'
PY="python3 07_aim2_explain.py --run $RUN --slide-dir data"
SB="sbatch --parsable --nodes=1 --ntasks=1 --output=$PROJ/logs/%x_%j.out --error=$PROJ/logs/%x_%j.err"
J1=$($SB -J aim2_select -p gpu --gres=gpu:1 --exclude=gpu102 -c 8 --mem=64G -t 1-00:00:00 \
  --wrap "$ENV && $PY --stage select --device cuda")
J2=$($SB -J aim2_tiles -p cpu -c 16 --mem=48G -t 1-00:00:00 -d afterok:$J1 \
  --wrap "$ENV && $PY --stage heatmaps --n-heatmaps 40 && $PY --stage tiles --workers 16")
J3=$($SB -J aim2_hovernet -p gpu --gres=gpu:1 --exclude=gpu102 -c 8 --mem=64G -t 2-00:00:00 -d afterok:$J2 \
  --wrap "$ENV && $PY --stage hovernet --hovernet-dir $HV_DIR --hovernet-ckpt $HV_CKPT --hovernet-python $HV_PY --workers 8")
J4=$($SB -J aim2_stats -p cpu -c 32 --mem=64G -t 1-00:00:00 -d afterok:$J3 \
  --wrap "$ENV && $PY --stage features --workers 32 && $PY --stage stats")
echo "Aim 2 on $RUN: select=$J1 -> heatmaps+tiles=$J2 -> hovernet=$J3 -> features+stats=$J4"
echo "results: $RUN/aim2/stats/summary.txt"
