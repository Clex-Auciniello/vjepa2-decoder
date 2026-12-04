#!/bin/bash
#SBATCH --job-name=e4-visual-render
#SBATCH --partition=gpuq
#SBATCH --account=did_robot_learning_359
#SBATCH --qos=did_robot_learning_359_gpuq_qos
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=7:00:00
#SBATCH --output=/mnt/beegfs/a.cuciniello9/vjepa2_decoder/logs/e4_visual_%j.out
#SBATCH --error=/mnt/beegfs/a.cuciniello9/vjepa2_decoder/logs/e4_visual_%j.err
set -euo pipefail

module load anaconda/3
eval "$(conda shell.bash hook)"
conda activate "${DECODER_ENV:-jepa_wms_decoder}"

WORKDIR=/mnt/beegfs/a.cuciniello9/vjepa2_decoder
RUN_NAME="${RUN_NAME:-E4_all_trajectories}"
ROOT="$WORKDIR/outputs/e4_validation/$RUN_NAME"
export HF_HOME="${DECODER_HF_HOME:-$WORKDIR/hf_cache}"
export PYTHONPATH="$WORKDIR/repos/jepa-wms:$WORKDIR/scripts:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

cd "$WORKDIR"
mkdir -p logs

if [[ ! -d "$ROOT/latents" ]]; then
  echo "ERROR: extracted latents not found: $ROOT/latents" >&2
  exit 1
fi

printf 'Rendering E4 already-extracted latents\n'
printf 'Latents: %s\n' "$ROOT/latents"
printf 'Results: %s\n' "$ROOT/results"
printf 'Encoder MAE: reported ONLY (never blocks rendering)\n'
printf 'Postfilter: %s\n' "${POSTFILTER:-none}"

ARGS=(
  --latents-root "$ROOT/latents"
  --output-root "$ROOT/results"
  --decoder-checkpoint "$WORKDIR/runs/meta_decoder_stage2/best.pt"
  --encoder "$WORKDIR/checkpoints/vjepa2-vitl-fpc64-256"
  --encoder-preprocess decoder
  --postfilter "${POSTFILTER:-none}"
  --fps "${FPS:-10}"
  --sheet-frames 10
  --save-panel-pngs
  --save-wm-pngs
)
if [[ "${FORCE_RENDER:-0}" == "1" ]]; then
  ARGS+=(--force-render)
fi

srun python -u "$WORKDIR/scripts/e4_render_decoder_qualitative.py" "${ARGS[@]}"
echo 'E4 qualitative rendering completed.'
