#   sbatch Code/sim_run.sbatch --worlds 32 --steps 2000000                                 # extra args go to train_racer.py
#   sbatch Code/sim_run.sbatch --splat                                                     # perception sees the splat (gsplat on this GPU)
#   python Code/train_racer.py --splat --splat-backend gpu --worlds 2 --steps 64 --rollout 16   # quick GPU check first, on an interactive node
#   RUN=racer sbatch Code/sim_run.sbatch --resume runs/racer/latest.pkl                    # carry on in runs/racer/
#   sbatch Code/sim_run.sbatch --eval runs/racer/best.pkl                                  # evaluate a checkpoint
# Submit from the repo root (the folder with Code/, scene/).
# Everything for one job lands in runs/<RUN>/ (default racer_<job id>):
#   progress.csv, latest.pkl, best.pkl, train_log.txt
#SBATCH -J p5_train
#SBATCH -p academic
#SBATCH --account rbe595
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 08:00:00
#SBATCH -o slurm-p5_train-%j.out

set -eo pipefail
module load cuda12.6/toolkit/12.6.3          # same toolkit as the P4 job
PY=${PY:-$HOME/.conda/envs/ar_p5/bin/python}
RUN=${RUN:-racer_${SLURM_JOB_ID:-local_$(date +%Y%m%d-%H%M%S)}}
export PATH="$(dirname "$PY"):$PATH"
export XLA_PYTHON_CLIENT_PREALLOCATE=false   # JAX/MJX: allocate GPU memory as needed, not 75% up front
export PYTHONUNBUFFERED=1                    # progress lines reach the log as they happen
cd "${SLURM_SUBMIT_DIR:-$PWD}"

echo "node: $(hostname)   job: ${SLURM_JOB_ID:-local}   run: runs/$RUN   args: $*"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
"$PY" -c "import jax; print('jax', jax.__version__, jax.devices())" || true
echo "sw - 1, gb - 100, pw - 50, crash_p - -300, --miss_p - -10 --finish_bonus = 1000, step_p - .05, --close_call_penalty = 0.0"
OUT="runs/$RUN"
mkdir -p "$OUT"
set +e
"$PY" Code/train_racer.py --score_weight 1 --gate_bonus 100 --progress_weight 50 --crash_penalty -300 --miss_penalty -10 --finish_bonus 1000 --step_penalty -.05 --close_call_penalty 0.0 --run "$RUN" "$@" 2>&1 | tee "$OUT/train_log.txt"
STATUS=${PIPESTATUS[0]}
set -e

echo "results in $OUT"
exit "$STATUS"