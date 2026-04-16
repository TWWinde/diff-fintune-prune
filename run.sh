#!/bin/bash

# Job configuration
#SBATCH -J dit
#SBATCH --output=/scratch/fs201038/wt93384/projects/DiT/out/out_%j.out
#SBATCH --error=/scratch/fs201038/wt93384/projects/DiT/out/err_%j.err

#SBATCH --partition=zen4_0768_h100x4
#SBATCH --qos=zen4_0768_h100x4
#SBATCH --gres=gpu:4
#SBATCH --time=20:00:00

#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=twwinau@gmail.com

module purge --force        
module load CUDA/12.4.0   

echo "Running on node(s): $SLURM_NODELIST"
echo "Allocated GPUs: $CUDA_VISIBLE_DEVICES"

PROJECT_ROOT=/scratch/fs201038/wt93384/projects/DiT
PY=/scratch/fs201038/wt93384/mamba_root/envs/dit/bin/python

cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT:$PYTHONPATH"

torchrun --nnodes=1 --nproc_per_node=4 train_sd3_lora_hard_mask_wds.py \
  --data-mode local \
  --local-dataset-dir /scratch/fs201038/wt93384/projects/DiT/data/generated_dataset_512 \
  --sd3-path /scratch/fs201038/wt93384/models/sd3-medium \
  --image-size 512 \
  --global-batch-size 32 \
  --num-train-steps 1000 \
  --mask-threshold 0.05 \

