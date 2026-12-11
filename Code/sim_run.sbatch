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
# charge for jerky flight (acceleration and action change: ~5-10% of progress). Every
# drone starts at the beginning of the course (no --random_start).
# Stopping is a failure as costly as a crash: a stall (3 s without getting 0.3 m
# closer to the next opening) or running out of time pays the crash penalty.
# Flying through an outbound board on the map alone (no detection folded into its estimate)
# costs --blind_penalty: less than a crash or a stall, so a blind pass still beats giving up.
# It also forfeits that gate's bonus (--blind_forfeit): later gates pay up to 200, more than
# the penalty, so without it a blind pass paid better than looking. And every frame within
# 1.5 m of the next board without a detection of it costs up to 5 (--unseen_penalty), however
# close or oblique: the look penalty is silent there, where the drone ends up flying blind.
# The pose the policy is told carries Vicon-like noise (StateNoise, on by default:
# --state-noise-pos/-drift/-yaw/-yaw-drift, all 0 to turn it off).
# Arguments given to sbatch ("$@") come last and override any of these.
REWARD="--score_weight 5 --noise --worlds 64 --steps 30000000 --rollout 128 --gate_bonus 50 --progress_weight 200 --crash_penalty -300 --miss_penalty -30 --finish_bonus 1000 --finish_bonus_min 300 --step_penalty -.05 --close_call_penalty -2.0 --crash_clearance 0.06 --align_weight 0 --look_penalty -10 --info_weight 200 --shift 0.3 --yaw 20 --accel_penalty -0.01 --action_rate_penalty -0.2 --stall_s 3 --stall_min_m 0.3 --stall_penalty -300 --slow_penalty -.75 --timeout_as_failure --blind_penalty -100 --blind_forfeit --unseen_penalty -5 --unseen_range 1.5"
STARTS=""
# The take-off turn RLRacer flies before the network (hold the start, yaw to face the
# first window): TAKEOFF_TURN=1 sbatch sim_run.sbatch turns it on in training too.
TAKEOFF=""
[ "${TAKEOFF_TURN:-0}" = 1 ] && TAKEOFF="--takeoff_turn"
# Exploration noise: std 0.37 (log -1.0) falling to 0.20 (log -1.6) over the run,
# scheduled rather than learned (the learned std only fell 0.61 -> 0.49 in 5M steps).
NOISE=""
# Reward schedule: over the whole run (--reward_ramp_steps, 0: total steps) each term
# below moves linearly from its _start value to the value in REWARD: jerk penalties
# 0 -> full (learn to pass the gates first, then fly smoothly), the crash penalty -50 -> -300.
# best.pkl is then chosen by race points, not return. The close-call penalty goes 0 -> full,
# and so does the slow penalty (hovering is not charged while the drone learns to fly safely).
# The speed penalties (slow, accel, action rate: --ramp_after_curriculum) stay at 0 until
# the curriculum reaches full difficulty, then ramp to full over the steps left.
# Curriculum: the courses start with the windows on one straight line, close together, and
# spread out to the real layout and its full --shift and --yaw, one of 20 stages each time
# 85% of the drones have flown the whole course (--curriculum_pass). Half the courses
# are mirrored throughout. Until the full difficulty, best.pkl is just the latest.
# Looking: windows move up to 0.3 m / 20 deg from the map (--shift/--yaw, race day's
# P5_MAP_JITTER test), so flying on the map alone misses; detections are noisier far
# away and seen obliquely, and are blended by locate() (LayoutNoise), so nearer, squarer, more
# looks give better estimates; --info_weight pays 200 per metre each frame's perception
# brings the estimate of the window flown to closer to the truth (it replaces the
# facing term, --align_weight 0). It only pays once a window is in view, so --look_penalty
# charges up to 2 a frame the next window goes undetected because the camera
# points to its side or the drone flies too far above or below it.
SCHEDULE="--accel_penalty_start 0 --action_rate_penalty_start 0 --crash_penalty_start -50 --close_call_penalty_start 0 --slow_penalty_start 0 --ramp_after_curriculum --curriculum_start 0 --curriculum_stages 20 --curriculum_pass 0.85 --mirror_prob 0.5"
echo "reward: $REWARD"
echo "schedule: $SCHEDULE"
echo "noise: $NOISE"
echo "starts: $STARTS"
# The drone: a new one every episode (hover_dynamics.DynamicsConfig: delay, lag, gains,
# thrust, drag), all of them the crazyflow drone with its parameters varied (none is
# Wrapper.py's SimDrone). Command latency: usually within the 66 ms frame (--dyn_delay_frames 1),
# with up to 10% of frames late, by up to 120 ms. The drones start as the nominal one and their
# ranges grow with the curriculum (--dyn_curriculum).
DYNAMICS="--dynamics random --dyn_delay_frames 1 --dyn_spike_prob 0.1 --dyn_spike_ms 120 --dyn_curriculum"
echo "dynamics: $DYNAMICS"
OUT="runs/$RUN"
mkdir -p "$OUT"
set +e
"$PY" Code/train_racer.py $REWARD $SCHEDULE $STARTS $TAKEOFF $NOISE $DYNAMICS --run "$RUN" "$@" 2>&1 | tee "$OUT/train_log.txt"
STATUS=${PIPESTATUS[0]}
set -e

echo "results in $OUT"
exit "$STATUS"
                  
