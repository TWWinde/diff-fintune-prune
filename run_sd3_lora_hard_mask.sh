#!/bin/bash

# Job configuration
#SBATCH -J sd3_hard_mask
#SBATCH --output=/scratch/fs201038/wt93384/projects/DiT/out/out_%j.out
#SBATCH --error=/scratch/fs201038/wt93384/projects/DiT/out/err_%j.err

#SBATCH --partition=zen4_0768_h100x4
#SBATCH --qos=zen4_0768_h100x4
#SBATCH --gres=gpu:4
#SBATCH --time=08:00:00

#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=twwinau@gmail.com

module purge --force
module load CUDA/12.4.0

echo "Running on node(s): $SLURM_NODELIST"
echo "Allocated GPUs:     $CUDA_VISIBLE_DEVICES"

PROJECT_ROOT=/scratch/fs201038/wt93384/projects/DiT
DATA_PATH=/scratch/fs201038/wt93384/projects/compression_compensation/data/val

cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT:$PYTHONPATH"

eval "$(/scratch/fs201038/wt93384/mamba_root/bin/conda shell.bash hook)"
conda activate dit

echo "============================================"
echo "  SD3 Medium LoRA + Hard Gate Mask Pruning"
echo "  Lambda sparse:   0.3"
echo "  LoRA rank:       8"
echo "  Mask threshold:  0.05"
echo "  Batch size:      32 (SD3 is large)"
echo "  Image size:      512"
echo "============================================"

torchrun --nnodes=1 --nproc_per_node=4 train_sd3_lora_hard_mask.py \
    --data-path "$DATA_PATH" \
    --sd3-path /scratch/fs201038/wt93384/models/sd3-medium \
    --image-size 512 \
    --lambda-sparse 0.3 \
    --lora-rank 8 \
    --lora-alpha 16 \
    --mask-threshold 0.05 \
    --mask-lr 1e-2 \
    --lr 5e-4 \
    --epochs 50 \
    --global-batch-size 32 \
    --log-every 50 \
    --ckpt-every 2000 \
    --sample-steps 20 \
    --grad-clip 1.0

echo "Training finished at $(date)"
