#!/bin/bash
#SBATCH --job-name=E4-vjepa-compare
#SBATCH --partition=gpuq
#SBATCH --account=did_robot_learning_359
#SBATCH --qos=did_robot_learning_359_gpuq_qos
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=07:00:00
#SBATCH --output=/mnt/beegfs/a.cuciniello9/vjepa2_decoder/logs/e4_compare_%j.out
#SBATCH --error=/mnt/beegfs/a.cuciniello9/vjepa2_decoder/logs/e4_compare_%j.err
set -euo pipefail

module load anaconda/3
eval "$(conda shell.bash hook)"

WORKDIR=/mnt/beegfs/a.cuciniello9/vjepa2_decoder
VLA_REPO=/mnt/beegfs/a.cuciniello9/vla-jepa/vla-jepa-workspace
TRAINING_ROOT=/mnt/beegfs/frosa/Multi-Task-LFD-Framework/repo/Multi-Task-LFD-Training-Framework/training
DATASET_ROOT=/mnt/beegfs/a.cuciniello9/datasets/robotic/vla_jepa_offline_merged

E4_ROOT="${E4_ROOT:-$VLA_REPO/checkpoints/E4/checkpoint_A}"
DECODER_CKPT="${DECODER_CKPT:-$WORKDIR/runs/meta_decoder_stage3_e4_pkl/latest.pt}"
DECODER_ENCODER="${DECODER_ENCODER:-$WORKDIR/checkpoints/vjepa2-vitl-fpc64-256}"
RUN_NAME="${RUN_NAME:-E4_stage3_compare}"
LATENTS_ROOT="${LATENTS_ROOT:-$WORKDIR/outputs/e4_validation/$RUN_NAME/latents}"
RESULTS_ROOT="${RESULTS_ROOT:-$WORKDIR/outputs/e4_validation/$RUN_NAME/results}"

E4_TASKS="${E4_TASKS:-all}"
E4_EPISODE="${E4_EPISODE:-}"
EPISODES_PER_TASK="${EPISODES_PER_TASK:-3}"
MAX_EPISODES="${MAX_EPISODES:-0}"
MAX_WINDOWS="${MAX_WINDOWS:-0}"
WINDOW_STRIDE="${WINDOW_STRIDE:-2}"
E4_BATCH_SIZE="${E4_BATCH_SIZE:-1}"
SKIP_EXTRACT="${SKIP_EXTRACT:-0}"
OVERWRITE_LATENTS="${OVERWRITE_LATENTS:-0}"
OVERWRITE_RENDER="${OVERWRITE_RENDER:-0}"
NO_VIDEOS="${NO_VIDEOS:-0}"
FPS="${FPS:-10}"

cd "$WORKDIR"
mkdir -p "$WORKDIR/logs" "$LATENTS_ROOT" "$RESULTS_ROOT"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4

echo "==== E4 vs V-JEPA2 Stage 3 — FINAL COMPARISON ===="
echo "Job: ${SLURM_JOB_ID:-n/a}"
echo "WM: $E4_ROOT"
echo "Decoder: $DECODER_CKPT"
echo "Dataset: $DATASET_ROOT"
echo "Latents: $LATENTS_ROOT"
echo "Results: $RESULTS_ROOT"
echo "Extract: $([[ "$SKIP_EXTRACT" == 1 ]] && echo skip || echo run)"
echo "Tasks: $E4_TASKS | Trajectories per task: $EPISODES_PER_TASK | No image filters"
nvidia-smi -L

if [[ "$SKIP_EXTRACT" != "1" ]]; then
  # Uses E4's exact, causal LeRobot implementation and real front+gripper.
  conda activate "${VLA_JEPA_ENV:-vla_jepa_ddp}"
  export PYTHONPATH="$VLA_REPO/src:$VLA_REPO:$TRAINING_ROOT:$TRAINING_ROOT/multi_task_il/datasets:${PYTHONPATH:-}"
  extract=(
    --checkpoint-root "$E4_ROOT"
    --dataset-root "$DATASET_ROOT"
    --output-root "$LATENTS_ROOT"
    --tasks "$E4_TASKS"
    --episodes-per-task "$EPISODES_PER_TASK"
    --max-episodes "$MAX_EPISODES"
    --max-windows "$MAX_WINDOWS"
    --window-stride "$WINDOW_STRIDE"
    --batch-size "$E4_BATCH_SIZE"
  )
  if [[ -n "$E4_EPISODE" ]]; then extract+=(--episode "$E4_EPISODE"); fi
  if [[ "$OVERWRITE_LATENTS" == "1" ]]; then extract+=(--overwrite); fi
  echo '==== PHASE 1: extracting E4 causal latents ===='
  srun --ntasks=1 python -u "$WORKDIR/scripts/e4_compare_extract.py" "${extract[@]}"
fi

# The Meta decoder is isolated in its own Conda env (no need to merge deps).
conda activate "${DECODER_ENV:-jepa_wms_decoder}"
export PYTHONPATH="$WORKDIR/repos/jepa-wms:$WORKDIR/scripts:${PYTHONPATH:-}"
export HF_HOME="${DECODER_HF_HOME:-$WORKDIR/hf_cache}"
render=(
  --latents-root "$LATENTS_ROOT"
  --output-root "$RESULTS_ROOT"
  --decoder-checkpoint "$DECODER_CKPT"
  --encoder "$DECODER_ENCODER"
  --tasks "$E4_TASKS"
  --episodes-per-task "$EPISODES_PER_TASK"
  --fps "$FPS"
  --save-wm-only
)
if [[ "$OVERWRITE_RENDER" == "1" ]]; then render+=(--overwrite); fi
if [[ "$NO_VIDEOS" == "1" ]]; then render+=(--no-videos); fi

echo '==== PHASE 2: decoder Stage 3 + PNGs + MP4 ===='
srun --ntasks=1 python -u "$WORKDIR/scripts/e4_compare_render.py" "${render[@]}"
echo "DONE. Output: $RESULTS_ROOT"
