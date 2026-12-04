#!/bin/bash
#SBATCH --job-name=vjepa-dec-smoke
#SBATCH --partition=gpuq
#SBATCH --account=did_robot_learning_359
#SBATCH --qos=did_robot_learning_359_gpuq_qos
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=/mnt/beegfs/a.cuciniello9/vjepa2_decoder/logs/dec_smoke_%j.out
#SBATCH --error=/mnt/beegfs/a.cuciniello9/vjepa2_decoder/logs/dec_smoke_%j.err

set -euo pipefail
module load anaconda/3
eval "$(conda shell.bash hook)"
conda activate jepa_wms_decoder

export WORKDIR=/mnt/beegfs/a.cuciniello9/vjepa2_decoder
export PYTHONPATH="$WORKDIR/repos/jepa-wms:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4
export HF_HOME="$WORKDIR/hf_cache"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONPATH="/mnt/beegfs/frosa/Multi-Task-LFD-Framework/repo/Multi-Task-LFD-Training-Framework/training:${PYTHONPATH:-}"


cd "$WORKDIR"
python -u "$WORKDIR/scripts/train_meta_decoder.py" \
  --data-root "$WORKDIR/datasets/front_real_episodes" \
  --encoder "$WORKDIR/checkpoints/vjepa2-vitl-fpc64-256" \
  --output "$WORKDIR/runs/meta_decoder_smoke" \
  --batch-size 4 --workers 2 --epochs 1 \
  --patience 10 --smoke-test
