#!/bin/bash
#SBATCH -J p5_test
#SBATCH -p academic
#SBATCH --account rbe595
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 01:00:00
#SBATCH -o slurm-p5_test-%j.out

# Fly a trained racer through Wrapper.py, rendered on the GPU. Submit from p5/:
#
#   sbatch Code/test_racer.sbatch                            # racer_21
#   sbatch Code/test_racer.sbatch runs/<run>/best.pkl        # another checkpoint
#   SEEDS="1 2" sbatch Code/test_racer.sbatch                # fewer moved-map runs (SEEDS="": none)
#
# One run on the course as it is, then one per seed with the policy's map wrong by
# up to $JITTER (metres, degrees): race day's test, the same size as in training.
# Everything goes in runs/test_<job>/: summary at the end of the log, and per run
# log.txt, run.json, run.png and the FPV frames.

set -eo pipefail
module load cuda12.6/toolkit/12.6.3          # as sim_run.sbatch; gsplat compiles with it
PY=${PY:-$HOME/.conda/envs/ar_p5/bin/python}
export PATH="$(dirname "$PY"):$PATH"
export PYTHONUNBUFFERED=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false   # the export check uses JAX: leave the GPU memory to gsplat
PACK="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$PACK"
[ -f Code/Wrapper.py ] || { echo "submit this from the p5 folder (no Code/Wrapper.py in $PACK)"; exit 1; }

CKPT=${1:-racer_21/best.pkl}
# racer_21 is the local copy of job 2720896's run
if [ $# -eq 0 ] && [ ! -f "$CKPT" ]; then CKPT=runs/racer_2720896/best.pkl; fi
[ -f "$CKPT" ] || { echo "no checkpoint at $CKPT"; exit 1; }
SEEDS=${SEEDS-"1 2 3 4 5"}
JITTER=${JITTER:-0.3,20}
OUT="$PACK/runs/test_${SLURM_JOB_ID:-local_$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$OUT"

echo "node: $(hostname)   checkpoint: $CKPT   results: $OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
"$PY" -c "
import torch, gsplat, splat_hitl
assert torch.cuda.is_available(), 'torch sees no GPU'
print('torch', torch.__version__, ' gsplat', gsplat.__version__, ' splat_hitl', splat_hitl.__file__)"

export P5_RL_WEIGHTS="$OUT/racer.npz"        # not Code/weights/racer.npz, so nothing is overwritten
"$PY" tools/export_racer.py "$CKPT" -o "$P5_RL_WEIGHTS"

FAILED=0
fly() {                                      # fly NAME [JITTER]
    echo; echo "=== $1"
    mkdir -p "$OUT/$1"
    unset P5_MAP_JITTER
    if [ -n "${2:-}" ]; then export P5_MAP_JITTER="$2"; fi
    # in its own folder: the FPV frames are written to the current one
    (cd "$OUT/$1" && "$PY" "$PACK/Code/Wrapper.py" --worker-python "$PY" --pack "$PACK" \
        --policy policy:RLRacer --log run.json 2>&1 | tee log.txt) \
        || { echo "Wrapper.py failed: $1"; FAILED=1; }
}
fly nominal
for s in $SEEDS; do fly "jitter_$s" "$JITTER,$s"; done

echo; echo "=== summary: $CKPT"
"$PY" - "$OUT" <<'PYEOF'
import glob, json, os, sys
files = glob.glob(os.path.join(sys.argv[1], "*", "run.json"))
print("%-12s %7s %6s %9s  %s" % ("run", "points", "legs", "time (s)", "outcome"))
for f in sorted(files, key=lambda f: (os.path.basename(os.path.dirname(f)) != "nominal", f)):
    r = json.load(open(f))
    print("%-12s %7d %6d %9.2f  %s" % (os.path.basename(os.path.dirname(f)), r["points"],
                                      r["legs_passed"], r["time_s"], r["outcome"]))
PYEOF
echo "results in $OUT"
exit $FAILED
