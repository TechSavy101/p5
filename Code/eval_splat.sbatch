#!/bin/bash
#SBATCH -J p5_eval
#SBATCH -p academic
#SBATCH --account rbe595
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -o slurm-p5_eval-%j.out

# train_racer.py --eval on the Gaussian splat, with a video. Submit from p5/, with the model:
#
#   sbatch Code/eval_splat.sbatch runs/racer_<job id>/best.pkl
#   sbatch Code/eval_splat.sbatch runs/racer_<job id>/best.pkl --view 3      # film world 3, not 0
#   sbatch Code/eval_splat.sbatch runs/racer_<job id>/best.pkl --worlds 32 --wide
#
# Anything after the model goes to train_racer.py, and overrides what is set here.
# Results go in the model's folder: runs/racer_<job id>/race_video.gif, and race_eval.txt,
# the score of every world. The video is the drone's splat camera, with what it detected
# (splat_view.py), beside the MuJoCo chase view. Evaluating the same run again replaces both.

set -eo pipefail
[ $# -ge 1 ] || { echo "usage: sbatch Code/eval_splat.sbatch runs/racer_<job id>/best.pkl [train_racer.py flags]"; exit 1; }
MODEL=$1
shift
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[ -f Code/train_racer.py ] || { echo "submit this from the p5 folder (no Code/train_racer.py in $PWD)"; exit 1; }
[ -f "$MODEL" ] || { echo "no model at $MODEL (from $PWD)"; exit 1; }

module load cuda12.6/toolkit/12.6.3          # same toolkit as sim_run.sbatch; gsplat compiles with it
PY=${PY:-$HOME/.conda/envs/ar_p5/bin/python}
export PATH="$(dirname "$PY"):$PATH"
export XLA_PYTHON_CLIENT_PREALLOCATE=false   # JAX and gsplat share the GPU: allocate memory as needed
export PYTHONUNBUFFERED=1

OUT="$(dirname "$MODEL")"
VIDEO="$OUT/race_video.gif"
echo "node: $(hostname)   job: ${SLURM_JOB_ID:-local}   model: $MODEL   results: $OUT   args: $*"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
"$PY" -c "
import jax, torch, gsplat, imageio
assert torch.cuda.is_available(), 'torch sees no GPU'
print('jax', jax.__version__, jax.devices(), ' torch', torch.__version__, ' gsplat', gsplat.__version__)"

# The chase view is drawn by MuJoCo, without a display, through EGL. Where EGL does not
# work (some nodes have no libEGL), film the splat camera alone: that needs no OpenGL.
CAMERA=""
if GLERR=$(MUJOCO_GL=egl PYOPENGL_PLATFORM=egl "$PY" -c "
import mujoco
mujoco.Renderer(mujoco.MjModel.from_xml_string('<mujoco/>'), 64, 64)" 2>&1); then
    export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
else
    CAMERA="--camera-only"
    unset MUJOCO_GL PYOPENGL_PLATFORM        # importing mujoco fails if it is told to use a missing EGL
    echo "no EGL on this node ($(tail -n 1 <<< "$GLERR")): the video is the splat camera alone, no chase view"
fi

# --splat-backend gpu: fail rather than fall back to the CPU's seconds per frame
set +e
"$PY" Code/train_racer.py --eval "$MODEL" --splat --splat-backend gpu --worlds 16 \
    --video "$VIDEO" $CAMERA "$@" 2>&1 | tee "$OUT/race_eval.txt"
STATUS=${PIPESTATUS[0]}
set -e

echo "results in $OUT"
exit "$STATUS"
