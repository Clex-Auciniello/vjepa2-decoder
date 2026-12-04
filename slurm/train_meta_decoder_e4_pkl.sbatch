#!/bin/bash
#SBATCH --job-name=vjepa-dec-e4-500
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
#SBATCH --output=/mnt/beegfs/a.cuciniello9/vjepa2_decoder/logs/dec_e4_trainonly_%j.out
#SBATCH --error=/mnt/beegfs/a.cuciniello9/vjepa2_decoder/logs/dec_e4_trainonly_%j.err
#SBATCH --exclusive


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

DATA_ROOT=/mnt/beegfs/a.cuciniello9/datasets/robotic/vla_jepa_offline_merged
OUTPUT="$WORKDIR/runs/meta_decoder_stage3_e4_pkl"
STAGE2="$WORKDIR/runs/meta_decoder_stage2/best.pt"
ENCODER="$WORKDIR/checkpoints/vjepa2-vitl-fpc64-256"
TASK_IDS="${TASK_IDS:-1,2,3,4,6,7,8,9,11,12,13,14}"
MAX_RUNTIME_SECONDS="${MAX_RUNTIME_SECONDS:-24600}" # 6h50, margine di 10 minuti sul walltime SLURM
SAVE_EVERY_STEPS="${SAVE_EVERY_STEPS:-100}"

EXTRA=()
if [[ "${SMOKE_TEST:-0}" == "1" ]]; then
  OUTPUT="$WORKDIR/runs/meta_decoder_stage3_e4_pkl_smoke"
  EXTRA+=(--smoke-test)
fi
if [[ "${RESUME:-0}" == "1" ]]; then
  EXTRA+=(--resume)
else
  EXTRA+=(--init-checkpoint "$STAGE2")
fi

mkdir -p "$OUTPUT"
echo "Host=${SLURM_JOB_NODELIST:-unknown} GPU=${CUDA_VISIBLE_DEVICES:-unknown}"
echo "DATA_ROOT=$DATA_ROOT"
echo "OUTPUT=$OUTPUT"
echo "TASK_IDS=$TASK_IDS"
echo "Training solo Meta decoder: NO validation, NO early stopping, NO LR scheduler"
echo "Epoch cap=500; Python time budget=${MAX_RUNTIME_SECONDS}s; SLURM=7h"
echo "RESUME=${RESUME:-0} SMOKE_TEST=${SMOKE_TEST:-0} SAVE_EVERY_STEPS=$SAVE_EVERY_STEPS"
nvidia-smi -L

srun --ntasks=1 torchrun --standalone --nnodes=1 --nproc-per-node=4 \
  "$WORKDIR/scripts/train_meta_decoder.py" \
  --data-root "$DATA_ROOT" \
  --task-ids "$TASK_IDS" \
  --encoder "$ENCODER" \
  --output "$OUTPUT" \
  --epochs 500 --batch-size 4 --workers 4 \
  --lr 1e-5 --weight-decay 0.1 --stride 5 \
  --save-every-steps "$SAVE_EVERY_STEPS" \
  --max-runtime-seconds "$MAX_RUNTIME_SECONDS" \
  "${EXTRA[@]}" "$@"
