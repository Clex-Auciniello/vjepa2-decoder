#!/bin/bash
#SBATCH --job-name=E1-vjepa-compare
#SBATCH --partition=gpuq
#SBATCH --account=did_robot_learning_359
#SBATCH --qos=did_robot_learning_359_gpuq_qos
#SBATCH --exclude=gnode07,gnode13,gnode14
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=07:00:00
#SBATCH --output=/mnt/beegfs/a.cuciniello9/vjepa2_decoder/logs/e1_compare_%j.out
#SBATCH --error=/mnt/beegfs/a.cuciniello9/vjepa2_decoder/logs/e1_compare_%j.err
set -euo pipefail

module load anaconda/3
eval "$(conda shell.bash hook)"

WORKDIR=/mnt/beegfs/a.cuciniello9/vjepa2_decoder
VLA_REPO=/mnt/beegfs/a.cuciniello9/vla-jepa/vla-jepa-workspace
TRAINING_ROOT=/mnt/beegfs/frosa/Multi-Task-LFD-Framework/repo/Multi-Task-LFD-Training-Framework/training
BASE_PYTHONPATH="${PYTHONPATH:-}"

DATASET_ROOT="${DATASET_ROOT:-/mnt/beegfs/a.cuciniello9/datasets/robotic/exploration_preprocessed}"
# An E1 parent directory chooses the checkpoint with the highest checkpoint_meta.sequence.
# Set E1_ROOT to checkpoint_A or checkpoint_B if a specific slot is required.
E1_ROOT="${E1_ROOT:-$VLA_REPO/checkpoints/E1}"
DECODER_CKPT="${DECODER_CKPT:-$WORKDIR/runs/meta_decoder_e1_exploration_scratch/latest.pt}"
DECODER_ENCODER="${DECODER_ENCODER:-$WORKDIR/checkpoints/vjepa2-vitl-fpc64-256}"
RUN_NAME="${RUN_NAME:-E1_exploration_decoder_compare}"
LATENTS_ROOT="${LATENTS_ROOT:-$WORKDIR/outputs/e1_validation/$RUN_NAME/latents}"
RESULTS_ROOT="${RESULTS_ROOT:-$WORKDIR/outputs/e1_validation/$RUN_NAME/results}"

# E1 has exploration IDs (E00001...), NOT task_XX. Default: 3 episodes total.
E1_EPISODES="${E1_EPISODES:-}"              # e.g. E00001,E00220,E00440
MAX_EPISODES="${MAX_EPISODES:-3}"           # 0 = all if E1_EPISODES is empty
MAX_WINDOWS="${MAX_WINDOWS:-0}"             # 0 = all PRECOMPUTED E1 windows / episode
E1_BATCH_SIZE="${E1_BATCH_SIZE:-1}"
SKIP_EXTRACT="${SKIP_EXTRACT:-0}"
OVERWRITE_LATENTS="${OVERWRITE_LATENTS:-0}"
OVERWRITE_RENDER="${OVERWRITE_RENDER:-0}"
NO_VIDEOS="${NO_VIDEOS:-0}"
SAVE_WM_ONLY="${SAVE_WM_ONLY:-1}"
FPS="${FPS:-10}"

export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
cd "$WORKDIR"
mkdir -p "$WORKDIR/logs" "$LATENTS_ROOT" "$RESULTS_ROOT"

echo "==== E1 exploration: WM vs V-JEPA2 Meta decoder (scratch) ===="
echo "Host: ${SLURM_JOB_NODELIST:-unknown}; Job: ${SLURM_JOB_ID:-unknown}"
echo "Dataset: $DATASET_ROOT"
echo "E1 checkpoint root: $E1_ROOT"
echo "Decoder checkpoint: $DECODER_CKPT"
echo "Latents: $LATENTS_ROOT"
echo "Results: $RESULTS_ROOT"
echo "Episodes: ${E1_EPISODES:-first $MAX_EPISODES sorted E*} | Windows: original window_prompts"
echo "No reconstruction filters or embedding-MAE gates"
nvidia-smi -L

if [[ "$SKIP_EXTRACT" != "1" ]]; then
  conda activate "${VLA_JEPA_ENV:-vla_jepa_ddp}"
  export PYTHONPATH="$VLA_REPO/src:$VLA_REPO:$TRAINING_ROOT:$TRAINING_ROOT/multi_task_il/datasets:$BASE_PYTHONPATH"
  extract=(
    --checkpoint-root "$E1_ROOT"
    --dataset-root "$DATASET_ROOT"
    --output-root "$LATENTS_ROOT"
    --max-episodes "$MAX_EPISODES"
    --max-windows "$MAX_WINDOWS"
    --batch-size "$E1_BATCH_SIZE"
  )
  if [[ -n "$E1_EPISODES" ]]; then extract+=(--episodes "$E1_EPISODES"); fi
  if [[ "$OVERWRITE_LATENTS" == "1" ]]; then extract+=(--overwrite); fi
  echo '==== PHASE 1: E1 Qwen + WM latent inference ===='
  srun --ntasks=1 python -u "$WORKDIR/scripts/e1_compare_extract.py" "${extract[@]}"
fi

conda activate "${DECODER_ENV:-jepa_wms_decoder}"
export PYTHONPATH="$WORKDIR/repos/jepa-wms:$WORKDIR/scripts:$BASE_PYTHONPATH"
export HF_HOME="${DECODER_HF_HOME:-$WORKDIR/hf_cache}"
render=(
  --latents-root "$LATENTS_ROOT"
  --output-root "$RESULTS_ROOT"
  --decoder-checkpoint "$DECODER_CKPT"
  --encoder "$DECODER_ENCODER"
  --max-episodes "$MAX_EPISODES"
  --fps "$FPS"
)
if [[ -n "$E1_EPISODES" ]]; then render+=(--episodes "$E1_EPISODES"); fi
if [[ "$OVERWRITE_RENDER" == "1" ]]; then render+=(--overwrite); fi
if [[ "$NO_VIDEOS" == "1" ]]; then render+=(--no-videos); fi
if [[ "$SAVE_WM_ONLY" == "1" ]]; then render+=(--save-wm-only); fi

echo '==== PHASE 2: E1 scratch Meta decoder, lossless PNG + optional MP4 ===='
srun --ntasks=1 python -u "$WORKDIR/scripts/e1_compare_render.py" "${render[@]}"
echo "DONE: $RESULTS_ROOT"
