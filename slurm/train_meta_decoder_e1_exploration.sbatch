#!/bin/bash
#SBATCH --job-name=vjepa-dec-e1-scratch
#SBATCH --partition=gpuq
#SBATCH --account=did_robot_learning_359
#SBATCH --qos=did_robot_learning_359_gpuq_qos
#SBATCH --exclude=gnode07,gnode13,gnode14
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:4
#SBATCH --exclusive
#SBATCH --cpus-per-task=24
#SBATCH --mem=128G
#SBATCH --time=07:00:00
#SBATCH --output=/mnt/beegfs/a.cuciniello9/vjepa2_decoder/logs/dec_e1_train_%j.out
#SBATCH --error=/mnt/beegfs/a.cuciniello9/vjepa2_decoder/logs/dec_e1_train_%j.err

set -euo pipefail
module load anaconda/3
eval "$(conda shell.bash hook)"
conda activate jepa_wms_decoder

export WORKDIR=/mnt/beegfs/a.cuciniello9/vjepa2_decoder
export TRAINING_ROOT=/mnt/beegfs/frosa/Multi-Task-LFD-Framework/repo/Multi-Task-LFD-Training-Framework/training
export PYTHONPATH="$WORKDIR/repos/jepa-wms:$TRAINING_ROOT:$TRAINING_ROOT/multi_task_il/datasets:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4
export HF_HOME="$WORKDIR/hf_cache"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

cd "$WORKDIR"
mkdir -p "$WORKDIR/logs"

DATA_ROOT="${DATA_ROOT:-/mnt/beegfs/a.cuciniello9/datasets/robotic/exploration_preprocessed}"
OUTPUT="${OUTPUT:-$WORKDIR/runs/meta_decoder_e1_exploration_scratch}"
# This is the pretrained V-JEPA2 *encoder directory*, not a Meta decoder checkpoint.
ENCODER="$WORKDIR/checkpoints/vjepa2-vitl-fpc64-256"
MAX_RUNTIME_SECONDS="${MAX_RUNTIME_SECONDS:-24600}"  # 6h50, 10-min SLURM margin
SAVE_EVERY_STEPS="${SAVE_EVERY_STEPS:-100}"
LR="${LR:-5e-5}"

EXTRA=()
if [[ "${SMOKE_TEST:-0}" == "1" ]]; then
  OUTPUT="${OUTPUT}_smoke"
  EXTRA+=(--smoke-test)
fi
if [[ "${RESUME:-0}" == "1" ]]; then
  EXTRA+=(--resume)
else
  EXTRA+=(--scratch)
fi

mkdir -p "$OUTPUT"
echo "Host=${SLURM_JOB_NODELIST:-unknown} GPUs=${CUDA_VISIBLE_DEVICES:-unknown}"
echo "E1 exploration PKLs: $DATA_ROOT"
echo "Frozen V-JEPA2 encoder: $ENCODER"
echo "Random-initialized Meta decoder -> $OUTPUT"
echo "Training only, no WM, no val, no early stop, fixed LR=$LR"
echo "Use saved window_prompts starts (E1 online builder), no second image resize if 224x224"
echo "Epoch cap=500; Python budget=${MAX_RUNTIME_SECONDS}s; SLURM=7h"
echo "RESUME=${RESUME:-0} SMOKE_TEST=${SMOKE_TEST:-0} SAVE_EVERY_STEPS=$SAVE_EVERY_STEPS"
nvidia-smi -L

srun --ntasks=1 torchrun --standalone --nnodes=1 --nproc-per-node=4 \
  "$WORKDIR/scripts/train_meta_decoder.py" \
  --dataset-kind exploration \
  --data-root "$DATA_ROOT" \
  --encoder "$ENCODER" \
  --output "$OUTPUT" \
  --epochs 500 --batch-size 4 --workers 4 \
  --lr "$LR" --weight-decay 0.1 \
  --save-every-steps "$SAVE_EVERY_STEPS" \
  --max-runtime-seconds "$MAX_RUNTIME_SECONDS" \
  "${EXTRA[@]}" "$@"
