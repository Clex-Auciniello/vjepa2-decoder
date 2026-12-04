#!/bin/bash
#SBATCH --job-name=e4-rollout-extract
#SBATCH --partition=gpuq
#SBATCH --account=did_robot_learning_359
#SBATCH --qos=did_robot_learning_359_gpuq_qos
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=7:00:00
#SBATCH --output=/mnt/beegfs/a.cuciniello9/vjepa2_decoder/logs/e4_rollout_extract_%j.out
#SBATCH --error=/mnt/beegfs/a.cuciniello9/vjepa2_decoder/logs/e4_rollout_extract_%j.err
set -euo pipefail

module load anaconda/3
eval "$(conda shell.bash hook)"
conda activate "${WM_ENV:-vla_jepa_ddp}"

WORKDIR=/mnt/beegfs/a.cuciniello9/vjepa2_decoder
VLA_WORKDIR=/mnt/beegfs/a.cuciniello9/vla-jepa/vla-jepa-workspace
TRAINING_ROOT="${TRAINING_ROOT:-/mnt/beegfs/frosa/Multi-Task-LFD-Framework/repo/Multi-Task-LFD-Training-Framework/training}"
: "${PKL:?Export PKL with the absolute path of the rollout}"
: "${RUN_NAME:?Export a unique RUN_NAME for the rollout}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-$VLA_WORKDIR/checkpoints/E4/checkpoint_A}"
ROOT="$WORKDIR/outputs/e4_rollouts/$RUN_NAME"
export PYTHONPATH="$VLA_WORKDIR/src:$VLA_WORKDIR:$TRAINING_ROOT:$TRAINING_ROOT/multi_task_il/datasets:${PYTHONPATH:-}"
if [[ -n "${LEROBOT_SRC:-}" ]]; then export PYTHONPATH="$LEROBOT_SRC:$PYTHONPATH"; fi
# Use the existing WM environment/cache; optionally override if required.
if [[ -n "${WM_HF_HOME:-}" ]]; then export HF_HOME="$WM_HF_HOME"; fi
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
cd "$VLA_WORKDIR"
[[ -f "$PKL" ]] || { echo "Missing PKL: $PKL" >&2; exit 1; }
[[ -d "$CHECKPOINT_ROOT" ]] || { echo "Missing checkpoint: $CHECKPOINT_ROOT" >&2; exit 1; }
mkdir -p "$ROOT/latents"
ARGS=(
  --episode "$PKL"
  --checkpoint-root "$CHECKPOINT_ROOT"
  --output-root "$ROOT/latents"
  --image-source "${IMAGE_SOURCE:-model-input}"
  --window-stride "${WINDOW_STRIDE:-2}"
  --batch-size "${BATCH_SIZE:-1}"
  --max-windows "${MAX_WINDOWS:-0}"
)
if [[ -n "${PROMPT:-}" ]]; then ARGS+=(--prompt "$PROMPT"); fi
if [[ "${SWAP_DECODED_CHANNELS:-0}" == 1 ]]; then ARGS+=(--swap-decoded-channels); fi
if [[ "${FORCE_EXTRACT:-0}" == 1 ]]; then ARGS+=(--overwrite); fi
printf 'E4 rollout extraction\nPKL: %s\nCheckpoint: %s\nOutput: %s\n' "$PKL" "$CHECKPOINT_ROOT" "$ROOT/latents"
srun python -u "$WORKDIR/scripts/e4_extract_rollout_latents.py" "${ARGS[@]}"
echo 'E4 rollout latent extraction completed.'
