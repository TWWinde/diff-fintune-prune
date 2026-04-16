# DiT LoRA Gate Pruning & Sparsification

This repository extension introduces two methods for sparsifying the gate mechanisms in Diffusion Transformers (DiT) using LoRA fine-tuning. The goal is to identify and prune redundant attention and MLP channels by regularizing or masking the `adaLN_modulation` layers.

## Methods

### 1. Soft Sparsification (`train_lora_sparse.py`)
- **Mechanism**: Injects LoRA adapters into `adaLN_modulation` layers and adds an **L1 penalty** to the gate activations (`gate_msa` and `gate_mlp`).
- **Effect**: Pushes gate values toward zero during training. Gates become small but remain non-zero.
- **Best for**: Understanding channel importance and achieving soft redundancy reduction.

### 2. Learnable Hard Masking (`train_lora_hard_mask.py`)
- **Mechanism**: Learns a **binary 0/1 mask** for each gate channel using the **Straight-Through Estimator (STE)**.
- **Effect**: Truly "shuts off" channels. During the forward pass, masks are exactly 0 or 1. Gradients flow through a sigmoid for end-to-end learning.
- **Best for**: Structural pruning and immediate inference speedup by removing zeroed channels.

### 3. Stable Diffusion 3 (SD3) Support
Adapted the pruning pipeline for **SD3 Medium (MMDiT)**. It supports Flow Matching and real-time text encoding.
- **ImageNet Mode (`train_sd3_lora_hard_mask.py`)**: For class-based fine-tuning on ImageNet.
- **WebDataset Mode (`train_sd3_lora_hard_mask_wds.py`)**: For large-scale streaming datasets (e.g., CC3M, CC12M).
- **Features**: Supports LoRA injection into `AdaLayerNormZero` (image) and `AdaLayerNormZeroSingle` (text) streams.

---

## Quick Start

### Prerequisites
Ensure you have the DiT environment set up and pretrained weights downloaded.
```bash
python download.py DiT-XL-2-256x256.pt
```

### Running Hard Mask Pruning
```bash
torchrun --nnodes=1 --nproc_per_node=4 train_lora_hard_mask.py \
    --data-path /path/to/imagenet/val \
    --ckpt pretrained_models/DiT-XL-2-256x256.pt \
    --model DiT-XL/2 \
    --lambda-sparse 0.3 \
    --lora-rank 8 \
    --lr 5e-4 \
    --mask-lr 1e-2
```

### Running SD3 Hard Mask (CC3M WebDataset)
```bash
torchrun --nnodes=1 --nproc_per_node=4 train_sd3_lora_hard_mask_wds.py \
    --data-path "/path/to/cc3m-train-{0000..0575}.tar" \
    --sd3-path /path/to/sd3-medium \
    --image-size 512 \
    --lambda-sparse 0.1 \
    --lora-rank 8
```

---

## Key Hyperparameters

| Argument | Description | Recommended Value |
| :--- | :--- | :--- |
| `--lambda-sparse` | Strength of the sparsity penalty. Higher values prune more. | `0.1 - 1.0` |
| `--lora-rank` | Rank of the LoRA adapters. | `8 - 16` |
| `--mask-lr` | (Hard Mask only) Learning rate for mask scores. | `1e-2` (higher is better) |
| `--mask-init` | (Hard Mask only) Initial score. `5.0` starts all channels as ON. | `5.0` |

---

## Monitoring
During training, the scripts output statistics to track pruning progress:
- **`Diff Loss`**: Reconstruction quality (the standard diffusion Task).
- **`Mask / Sparse Loss`**: The penalty being applied.
- **`MSA/MLP Pruned%`**: Percentage of channels truly zeroed (Hard Mask only).
- **`Gate near-zero%`**: Percentage of gates with absolute value $< 0.01$ (Soft Sparsity).

## Batch Scripts
Ready-to-use SLURM scripts are available:
- `run_lora_sparse.sh`
- `run_lora_hard_mask.sh`
