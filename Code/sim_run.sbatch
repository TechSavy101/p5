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
REWARD="--score_weight 5 --noise --worlds 64 --steps 30000000 --rollout 128 --gate_bonus 50 --progress_weight 200 --crash_penalty -300 --miss_penalty -30 --finish_bonus 1000 --finish_bonus_min 300 --step_penalty -.05 --close_call_penalty -2.0 --crash_clearance 0.06 --align_weight 0 --look_penalty -10 --info_weight 200 --shift 0.3 --yaw 20 --accel_penalty -0.01 --action_rate_penalty -0.2 --stall_s 3 --stall_min_m 0.3 --stall_penalty -300 --slow_penalty -.75 --timeout_as_failure"
STARTS="--random_start --random_start_min_prob 0 --random_start_prob 1.00"
# Exploration noise: std 0.37 (log -1.0) falling to 0.20 (log -1.6) over the run,
# scheduled rather than learned (the learned std only fell 0.61 -> 0.49 in 5M steps).
NOISE=""
# Reward schedule: over the whole run (--reward_ramp_steps, 0: total steps) each term
# below moves linearly from its _start value to the value in REWARD: jerk penalties
# 0 -> full (learn to pass the gates first, then fly smoothly). The crash penalty goes
# -50 -> -300 with how much of the course the drone flies instead of with steps: full
# once it passes 80% of the legs (--crash_penalty_full_at; best over 200 episodes so far).
# best.pkl is then chosen by race points, not return. The close-call penalty goes 0 -> full.
# Course randomness (--shift, --yaw, --dz and --mirror_prob, the share of mirrored courses)
# grows from none, the layout Wrapper.py flies, to full over the first half of the run
# (--randomness_ramp_steps); until then best.pkl is just the latest.
# Looking: windows move up to 0.3 m / 20 deg from the map (--shift/--yaw, race day's
# P5_MAP_JITTER test), so flying on the map alone misses; detections are noisier far
# away and seen obliquely, and are blended by locate() (LayoutNoise), so nearer, squarer, more
# looks give better estimates; --info_weight pays 200 per metre each frame's perception
# brings the estimate of the window flown to closer to the truth (it replaces the
# facing term, --align_weight 0). It only pays once a window is in view, so --look_penalty
# charges up to 2 a frame the next window goes undetected because the camera
# points to its side or the drone flies too far above or below it.
SCHEDULE="--accel_penalty_start 0 --action_rate_penalty_start 0 --crash_penalty_start -50 --close_call_penalty_start 0 --randomness_start 0"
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
                  
