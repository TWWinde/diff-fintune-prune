#!/bin/bash

# Job configuration
#SBATCH -J dit_lora_sparse
#SBATCH --output=/scratch/fs201038/wt93384/projects/DiT/out/out_%j.out
#SBATCH --error=/scratch/fs201038/wt93384/projects/DiT/out/err_%j.err

#SBATCH --partition=zen4_0768_h100x4
#SBATCH --qos=zen4_0768_h100x4
#SBATCH --gres=gpu:4
#SBATCH --time=04:00:00

#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=twwinau@gmail.com

module purge --force
module load CUDA/12.4.0

echo "Running on node(s): $SLURM_NODELIST"
echo "Allocated GPUs: $CUDA_VISIBLE_DEVICES"
echo "Number of GPUs: $(echo $CUDA_VISIBLE_DEVICES | tr ',' '\n' | wc -l)"

PROJECT_ROOT=/scratch/fs201038/wt93384/projects/DiT
DATA_PATH=/scratch/fs201038/wt93384/projects/compression_compensation/data/val
CKPT_PATH=${PROJECT_ROOT}/pretrained_models/DiT-XL-2-256x256.pt

cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT:$PYTHONPATH"

# Activate conda environment
eval "$(/scratch/fs201038/wt93384/mamba_root/bin/conda shell.bash hook)"
conda activate dit

echo "============================================"
echo "  DiT LoRA Sparse Gate Training"
echo "  Model:        DiT-XL/2"
echo "  Lambda:       0.5"
echo "  LoRA rank:    8"
echo "  LoRA alpha:   16"
echo "  LR:           5e-4"
echo "  Epochs:       100"
echo "  Batch size:   256"
echo "============================================"

torchrun --nnodes=1 --nproc_per_node=4 train_lora_sparse.py \
    --data-path "$DATA_PATH" \
    --ckpt "$CKPT_PATH" \
    --model DiT-XL/2 \
    --image-size 256 \
    --num-classes 1000 \
    --lambda-sparse 0.3 \
    --lora-rank 8 \
    --lora-alpha 16 \
    --lr 5e-4 \
    --epochs 100 \
    --global-batch-size 256 \
    --log-every 50 \
    --ckpt-every 5000

echo "Training finished at $(date)"
