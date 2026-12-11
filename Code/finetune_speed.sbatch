#!/bin/bash
#SBATCH -J p5_speed
#SBATCH -p academic
#SBATCH --account rbe595
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 04:00:00
#SBATCH -o slurm-p5_speed-%j.out
# Finetune a trained racer for speed (Code/finetune_speed.py: its docstring says what changes).
#   sbatch Code/finetune_speed.sbatch runs/racer_X/best.pkl
#   sbatch Code/finetune_speed.sbatch runs/racer_X/best.pkl --time_scale 3 --steps 20000000 --takeoff_turn
# Flags after the checkpoint go to finetune_speed.py; after `--`, to train_racer.py.

set -eo pipefail
module load cuda12.6/toolkit/12.6.3
PY=${PY:-$HOME/.conda/envs/ar_p5/bin/python}
CKPT=${1:?usage: sbatch Code/finetune_speed.sbatch runs/<run>/best.pkl [flags]}
shift
RUN=${RUN:-$(basename "$(dirname "$CKPT")")_speed_${SLURM_JOB_ID:-local_$(date +%Y%m%d-%H%M%S)}}
export PATH="$(dirname "$PY"):$PATH"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONUNBUFFERED=1
cd "${SLURM_SUBMIT_DIR:-$PWD}"

echo "node: $(hostname)   job: ${SLURM_JOB_ID:-local}   from: $CKPT   run: runs/$RUN   args: $*"
OUT="runs/$RUN"
mkdir -p "$OUT"
set +e
"$PY" Code/finetune_speed.py "$CKPT" --run "$RUN" "$@" 2>&1 | tee "$OUT/train_log.txt"
STATUS=${PIPESTATUS[0]}
set -e
echo "results in $OUT"
exit "$STATUS"
