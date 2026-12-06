#!/bin/bash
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
# Reward, Swift-style (Kaufmann et al. 2023): progress dominates, no per-window bonus,
# a small facing term, a crash that costs a real share of the return, and a small
# charge for jerky flight (acceleration and action change: ~5-10% of progress). Random starts
# never fall below 25%, and half of them are placed before the unknown window, the
# turnaround behind it, or the first gate back, where the racer crashes most.
# Stopping is a failure as costly as a crash: a stall (3 s without getting 0.3 m
# closer to the next opening) or running out of time pays the crash penalty.
# Arguments given to sbatch ("$@") come last and override any of these.
REWARD="--score_weight 5 --noise --worlds 64 --steps 30000000 --rollout 128 --gate_bonus 50 --progress_weight 200 --crash_penalty -300 --miss_penalty -30 --finish_bonus 1000 --finish_bonus_min 300 --step_penalty -.05 --close_call_penalty 0.0 --align_weight 1.0 --accel_penalty -0.01 --action_rate_penalty -0.2 --stall_s 3 --stall_min_m 0.3 --stall_as_crash"
STARTS=""
# Exploration noise: std 0.37 (log -1.0) falling to 0.20 (log -1.6) over the run,
# scheduled rather than learned (the learned std only fell 0.61 -> 0.49 in 5M steps).
NOISE=""
# Reward schedule: over the whole run (--reward_ramp_steps, 0: total steps) each term
# below moves linearly from its _start value to the value in REWARD: jerk penalties
# 0 -> full (learn to pass the gates first, then fly smoothly), crash -50 -> -300,
# facing 0 -> 1.0 (rising steadily: first fly the course, then face the next window,
# which keeps it in the camera's view). best.pkl is then chosen by race points, not return.
SCHEDULE="--accel_penalty_start 0 --action_rate_penalty_start 0 --crash_penalty_start -50 --align_weight_start 0"
echo "reward: $REWARD"
echo "schedule: $SCHEDULE"
echo "noise: $NOISE"
echo "starts: $STARTS"
OUT="runs/$RUN"
mkdir -p "$OUT"
set +e
"$PY" Code/train_racer.py $REWARD $SCHEDULE $STARTS $NOISE --run "$RUN" "$@" 2>&1 | tee "$OUT/train_log.txt"
STATUS=${PIPESTATUS[0]}
set -e

echo "results in $OUT"
exit "$STATUS"
                  
