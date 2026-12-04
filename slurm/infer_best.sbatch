#!/bin/bash
#SBATCH --job-name=vjepa-dec-infer
#SBATCH --partition=gpuq
#SBATCH --account=did_robot_learning_359
#SBATCH --qos=did_robot_learning_359_gpuq_qos
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/mnt/beegfs/a.cuciniello9/vjepa2_decoder/logs/dec_infer_%j.out
#SBATCH --error=/mnt/beegfs/a.cuciniello9/vjepa2_decoder/logs/dec_infer_%j.err

set -euo pipefail
module load anaconda/3
eval "$(conda shell.bash hook)"
conda activate jepa_wms_decoder

export WORKDIR="/mnt/beegfs/a.cuciniello9/vjepa2_decoder"
export PYTHONPATH="$WORKDIR/repos/jepa-wms:$WORKDIR/scripts:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export HF_HOME="$WORKDIR/hf_cache"
export PYTHONPATH="/mnt/beegfs/frosa/Multi-Task-LFD-Framework/repo/Multi-Task-LFD-Training-Framework/training:${PYTHONPATH:-}"


cd "$WORKDIR"
mkdir -p "$WORKDIR/outputs" "$WORKDIR/logs"
echo "Node: ${SLURM_JOB_NODELIST:-unknown}; GPUs: ${CUDA_VISIBLE_DEVICES:-unknown}"
nvidia-smi -L

# Use the original fixed validation split; pick one held-out episode (index 0).
# If your cluster requires an account and QoS, pass them to sbatch with
#   sbatch --account=YOUR_ACCOUNT --qos=YOUR_QOS slurm/infer_best.sbatch
srun python -u "$WORKDIR/scripts/infer_meta_decoder.py" \
    --run-dir "$WORKDIR/runs/meta_decoder_stage2" \
    --encoder "$WORKDIR/checkpoints/vjepa2-vitl-fpc64-256" \
    --output-root "$WORKDIR/outputs" \
    --episode-index 0 \
    --fps 10
