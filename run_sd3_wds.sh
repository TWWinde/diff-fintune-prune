#!/bin/bash

# Job configuration
#SBATCH -J sd3_cc3m_mask
#SBATCH --output=/scratch/fs201038/wt93384/projects/DiT/out/sd3_wds_%j.out
#SBATCH --error=/scratch/fs201038/wt93384/projects/DiT/out/sd3_wds_%j.err

#SBATCH --partition=zen4_0768_h100x4
#SBATCH --qos=zen4_0768_h100x4
#SBATCH --gres=gpu:4
#SBATCH --time=24:00:00

#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=twwinau@gmail.com

module purge --force
module load CUDA/12.4.0

eval "$(/scratch/fs201038/wt93384/mamba_root/bin/conda shell.bash hook)"
conda activate dit

PROJECT_ROOT=/scratch/fs201038/wt93384/projects/DiT
# CC3M WebDataset pattern
DATA_PATH="/scratch/fs201038/wt93384/data/cc3m/cc3m-train-{0000..0575}.tar"
SD3_PATH="/scratch/fs201038/wt93384/models/sd3-medium"

cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT:$PYTHONPATH"

echo "========================================================="
echo "  SD3 Medium + CC3M WebDataset + Hard Mask Pruning"
echo "  Running on 4x H100 GPUs"
echo "========================================================="

# Note: Using a slightly smaller batch size per GPU (8) because 
# real-time text encoding (CLIP+T5) consumes extra VRAM.
# Global batch size: 8 * 4 = 32

torchrun --nnodes=1 --nproc_per_node=4 train_sd3_lora_hard_mask_wds.py \
    --data-path "$DATA_PATH" \
    --sd3-path "$SD3_PATH" \
    --image-size 512 \
    --lambda-sparse 0.1 \
    --lora-rank 8 \
    --mask-threshold 0.01 \
    --lr 5e-4 \
    --mask-lr 1e-2 \
    --global-batch-size 32 \
    --max-steps 50000 \
    --log-every 10 \
    --ckpt-every 1000 \
    --grad-clip 1.0

echo "Job finished at $(date)"


