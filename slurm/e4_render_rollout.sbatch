#!/bin/bash
#SBATCH --job-name=e4-rollout-render
#SBATCH --partition=gpuq
#SBATCH --account=did_robot_learning_359
#SBATCH --qos=did_robot_learning_359_gpuq_qos
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=7:00:00
#SBATCH --output=/mnt/beegfs/a.cuciniello9/vjepa2_decoder/logs/e4_rollout_render_%j.out
#SBATCH --error=/mnt/beegfs/a.cuciniello9/vjepa2_decoder/logs/e4_rollout_render_%j.err
set -euo pipefail

module load anaconda/3
eval "$(conda shell.bash hook)"
conda activate "${DECODER_ENV:-jepa_wms_decoder}"
WORKDIR=/mnt/beegfs/a.cuciniello9/vjepa2_decoder
: "${RUN_NAME:?Export the same RUN_NAME as the extraction job}"
ROOT="$WORKDIR/outputs/e4_rollouts/$RUN_NAME"
export HF_HOME="${DECODER_HF_HOME:-$WORKDIR/hf_cache}"
export PYTHONPATH="$WORKDIR/repos/jepa-wms:$WORKDIR/scripts:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
cd "$WORKDIR"
mkdir -p logs
# One rollout per run; render only after extraction has completed.
shopt -s nullglob
manifests=("$ROOT"/latents/task_*/*/manifest.json)
if [[ ${#manifests[@]} -ne 1 ]]; then
  echo "Expected exactly one completed rollout manifest, found ${#manifests[@]} in $ROOT/latents" >&2
  exit 1
fi
# Original renderer writes one comparison frame per window. Match nominal time by default.
RENDER_FPS="${FPS:-$(python -c 'import json,sys; print(float(sys.argv[2])/json.load(open(sys.argv[1]))["window_stride"])' "${manifests[0]}" "${SOURCE_FPS:-10}")}"
ARGS=(
  --latents-root "$ROOT/latents"
  --output-root "$ROOT/results"
  --decoder-checkpoint "$WORKDIR/runs/meta_decoder_stage3_e4_pkl/latest.pt"
  --encoder "$WORKDIR/checkpoints/vjepa2-vitl-fpc64-256"
  --encoder-preprocess decoder
  --postfilter "${POSTFILTER:-none}"
  --fps "$RENDER_FPS"
  --sheet-frames 10
  --save-panel-pngs
  --save-wm-pngs
)
if [[ "${FORCE_RENDER:-0}" == 1 || "${FORCE_EXTRACT:-0}" == 1 ]]; then ARGS+=(--force-render); fi
printf 'E4 rollout decoder\nLatents: %s\nResults: %s\nComparison FPS: %s\n' "$ROOT/latents" "$ROOT/results" "$RENDER_FPS"
srun python -u "$WORKDIR/scripts/e4_render_decoder_qualitative.py" "${ARGS[@]}"
echo 'E4 rollout rendering completed.'
