# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
LoRA fine-tuning script for DiT with gate sparsity regularization.

Goal: Fine-tune only the adaLN_modulation Linear layers (which produce
shift, scale, and **gate** values) via LoRA adapters. An L1 penalty on
the gate activations (gate_msa and gate_mlp) is added to the diffusion
loss to encourage sparsity — i.e. the model learns to shut off
unnecessary attention / MLP contributions per-sample and per-timestep.

Usage (single-node multi-GPU with torchrun):
    torchrun --nnodes=1 --nproc_per_node=4 train_lora_sparse.py \
        --data-path /path/to/imagenet/train \
        --ckpt pretrained_models/DiT-XL-2-256x256.pt \
        --model DiT-XL/2 \
        --lambda-sparse 0.01 \
        --lora-rank 8

Key differences from train.py:
    1. Loads a pretrained DiT checkpoint (--ckpt).
    2. Freezes ALL original parameters.
    3. Injects LoRA adapters into every DiTBlock.adaLN_modulation Linear.
    4. Registers forward hooks to collect gate_msa / gate_mlp activations.
    5. Adds L1(gate) * lambda_sparse to the diffusion loss.
    6. Saves only LoRA weights + EMA + optimizer in checkpoints (small).
"""

import torch
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torchvision.datasets import ImageFolder
from torchvision import transforms
import numpy as np
from collections import OrderedDict
from PIL import Image
from copy import deepcopy
from glob import glob
from time import time
import argparse
import logging
import math
import os

from models import DiT_models
from diffusion import create_diffusion
from diffusers.models import AutoencoderKL


#################################################################################
#                              LoRA Linear Layer                                #
#################################################################################

class LoRALinear(nn.Module):
    """
    Wraps a frozen nn.Linear with a low-rank residual: y = W_frozen @ x + (B @ A @ x) * (alpha / r).

    Only A and B are trainable. B is zero-initialized so the model
    starts out identical to the original pretrained network.
    """
    def __init__(self, original_linear: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.original_linear = original_linear
        # Freeze the original parameters
        for p in self.original_linear.parameters():
            p.requires_grad = False

        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r

        in_features = original_linear.in_features
        out_features = original_linear.out_features

        # LoRA decomposition: delta_W = B @ A, where A: (r, in), B: (out, r)
        self.lora_A = nn.Parameter(torch.empty(r, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))

        # Kaiming init for A so that the product B @ A starts at zero
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        base_out = self.original_linear(x)
        # LoRA branch: x @ A^T @ B^T * scaling
        lora_out = (x @ self.lora_A.T @ self.lora_B.T) * self.scaling
        return base_out + lora_out


#################################################################################
#                       LoRA Injection & Gate Hook Utilities                     #
#################################################################################

def inject_lora_into_model(model, lora_rank: int, lora_alpha: float, logger):
    """
    Replace every DiTBlock.adaLN_modulation's nn.Linear with a LoRALinear.
    Also replace FinalLayer.adaLN_modulation's nn.Linear.

    Returns:
        lora_params: list of all newly-created LoRA parameters (for the optimizer).
    """
    lora_params = []
    count = 0

    # --- DiT Blocks ---
    for i, block in enumerate(model.blocks):
        # adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden, 6*hidden))
        original_linear = block.adaLN_modulation[1]
        lora_linear = LoRALinear(original_linear, r=lora_rank, alpha=lora_alpha)
        block.adaLN_modulation[1] = lora_linear
        lora_params.extend([lora_linear.lora_A, lora_linear.lora_B])
        count += 1

    # --- Final Layer ---
    original_linear = model.final_layer.adaLN_modulation[1]
    lora_linear = LoRALinear(original_linear, r=lora_rank, alpha=lora_alpha)
    model.final_layer.adaLN_modulation[1] = lora_linear
    lora_params.extend([lora_linear.lora_A, lora_linear.lora_B])
    count += 1

    total_lora = sum(p.numel() for p in lora_params)
    logger.info(f"Injected LoRA (r={lora_rank}, alpha={lora_alpha}) into {count} Linear layers.")
    logger.info(f"Total trainable LoRA parameters: {total_lora:,}")
    return lora_params


def register_gate_hooks(model):
    """
    Attach forward hooks to every DiTBlock.adaLN_modulation.
    Each hook captures gate_msa and gate_mlp from the 6-way chunk.

    Returns:
        gate_activations: a list that is populated during forward().
                          You MUST call gate_activations.clear() before each forward.
        hook_handles:     list of hook handles (for cleanup if needed).
    """
    gate_activations = []
    hook_handles = []

    def make_hook():
        def hook_fn(module, input, output):
            # output shape: (B, 6 * hidden_size)
            # Chunk order: shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp
            chunks = output.chunk(6, dim=1)
            gate_msa = chunks[2]   # (B, hidden_size)
            gate_mlp = chunks[5]   # (B, hidden_size)
            gate_activations.append(gate_msa)
            gate_activations.append(gate_mlp)
        return hook_fn

    for block in model.blocks:
        h = block.adaLN_modulation.register_forward_hook(make_hook())
        hook_handles.append(h)

    return gate_activations, hook_handles


def compute_gate_sparsity_loss(gate_activations):
    """
    Compute the mean L1 norm of all collected gate activations.
    This encourages gate values to be close to zero (sparse).
    """
    if len(gate_activations) == 0:
        return torch.tensor(0.0)
    l1_sum = sum(torch.mean(torch.abs(g)) for g in gate_activations)
    return l1_sum / len(gate_activations)


def compute_gate_sparsity_stats(gate_activations):
    """
    Compute some useful monitoring statistics for gate sparsity.
    Returns a dict with:
        - mean_abs:   mean absolute gate value across all layers
        - frac_near_zero: fraction of gate elements with |val| < 0.01
    """
    if len(gate_activations) == 0:
        return {"mean_abs": 0.0, "frac_near_zero": 0.0}
    all_gates = torch.cat([g.reshape(-1) for g in gate_activations])
    mean_abs = torch.mean(torch.abs(all_gates)).item()
    frac_near_zero = (torch.abs(all_gates) < 0.01).float().mean().item()
    return {"mean_abs": mean_abs, "frac_near_zero": frac_near_zero}


#################################################################################
#                         LoRA State Dict Utilities                             #
#################################################################################

def get_lora_state_dict(model):
    """
    Extract only the LoRA parameters from the model state_dict.
    """
    lora_sd = OrderedDict()
    for name, param in model.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            lora_sd[name] = param.data.clone()
    return lora_sd


def load_lora_state_dict(model, lora_sd):
    """
    Load only LoRA parameters back into the model (partial load).
    """
    model_sd = model.state_dict()
    for name, param in lora_sd.items():
        if name in model_sd:
            model_sd[name].copy_(param)
        else:
            print(f"Warning: LoRA key '{name}' not found in model, skipping.")


#################################################################################
#                             Training Helper Functions                         #
#################################################################################

@torch.no_grad()
def update_ema(ema_model, model, decay=0.9999):
    """
    Step the EMA model towards the current model.
    Only updates parameters that require grad (i.e. LoRA params).
    """
    ema_params = OrderedDict(ema_model.named_parameters())
    model_params = OrderedDict(model.named_parameters())
    for name, param in model_params.items():
        if name in ema_params:
            ema_params[name].mul_(decay).add_(param.data, alpha=1 - decay)


def requires_grad(model, flag=True):
    """
    Set requires_grad flag for all parameters in a model.
    """
    for p in model.parameters():
        p.requires_grad = flag


def cleanup():
    """
    End DDP training.
    """
    dist.destroy_process_group()


def create_logger(logging_dir):
    """
    Create a logger that writes to a log file and stdout.
    """
    if dist.get_rank() == 0:  # real logger
        logging.basicConfig(
            level=logging.INFO,
            format='[\033[34m%(asctime)s\033[0m] %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S',
            handlers=[logging.StreamHandler(), logging.FileHandler(f"{logging_dir}/log.txt")]
        )
        logger = logging.getLogger(__name__)
    else:  # dummy logger (does nothing)
        logger = logging.getLogger(__name__)
        logger.addHandler(logging.NullHandler())
    return logger


def center_crop_arr(pil_image, image_size):
    """
    Center cropping implementation from ADM.
    """
    while min(*pil_image.size) >= 2 * image_size:
        pil_image = pil_image.resize(
            tuple(x // 2 for x in pil_image.size), resample=Image.BOX
        )
    scale = image_size / min(*pil_image.size)
    pil_image = pil_image.resize(
        tuple(round(x * scale) for x in pil_image.size), resample=Image.BICUBIC
    )
    arr = np.array(pil_image)
    crop_y = (arr.shape[0] - image_size) // 2
    crop_x = (arr.shape[1] - image_size) // 2
    return Image.fromarray(arr[crop_y: crop_y + image_size, crop_x: crop_x + image_size])


#################################################################################
#                                  Training Loop                                #
#################################################################################

def main(args):
    """
    Fine-tunes a pretrained DiT model with LoRA on adaLN layers
    and L1 gate sparsity regularization.
    """
    assert torch.cuda.is_available(), "Training currently requires at least one GPU."

    # -------------------------------------------------------------------------
    # 1. Setup DDP
    # -------------------------------------------------------------------------
    dist.init_process_group("nccl")
    assert args.global_batch_size % dist.get_world_size() == 0, \
        f"Batch size must be divisible by world size."
    rank = dist.get_rank()
    device = rank % torch.cuda.device_count()
    seed = args.global_seed * dist.get_world_size() + rank
    torch.manual_seed(seed)
    torch.cuda.set_device(device)
    print(f"Starting rank={rank}, seed={seed}, world_size={dist.get_world_size()}.")

    # -------------------------------------------------------------------------
    # 2. Setup experiment folder
    # -------------------------------------------------------------------------
    if rank == 0:
        os.makedirs(args.results_dir, exist_ok=True)
        experiment_index = len(glob(f"{args.results_dir}/*"))
        model_string_name = args.model.replace("/", "-")
        experiment_dir = (
            f"{args.results_dir}/{experiment_index:03d}-{model_string_name}"
            f"-LoRA-r{args.lora_rank}-sparse{args.lambda_sparse}"
        )
        checkpoint_dir = f"{experiment_dir}/checkpoints"
        os.makedirs(checkpoint_dir, exist_ok=True)
        logger = create_logger(experiment_dir)
        logger.info(f"Experiment directory created at {experiment_dir}")
    else:
        logger = create_logger(None)

    # -------------------------------------------------------------------------
    # 3. Create model & load pretrained checkpoint
    # -------------------------------------------------------------------------
    assert args.image_size % 8 == 0, "Image size must be divisible by 8 (for the VAE encoder)."
    latent_size = args.image_size // 8
    model = DiT_models[args.model](
        input_size=latent_size,
        num_classes=args.num_classes
    )

    # Load pretrained weights
    if args.ckpt is not None:
        ckpt = torch.load(args.ckpt, map_location="cpu")
        # Support both raw state_dict and wrapped checkpoint formats
        if "model" in ckpt:
            state_dict = ckpt["model"]
        elif "ema" in ckpt:
            state_dict = ckpt["ema"]
        else:
            state_dict = ckpt
        model.load_state_dict(state_dict, strict=True)
        logger.info(f"Loaded pretrained checkpoint from {args.ckpt}")
    else:
        logger.info("No checkpoint provided — starting from randomly initialized model.")

    # -------------------------------------------------------------------------
    # 4. Freeze ALL parameters, then inject LoRA (only LoRA is trainable)
    # -------------------------------------------------------------------------
    requires_grad(model, False)
    lora_params = inject_lora_into_model(
        model, lora_rank=args.lora_rank, lora_alpha=args.lora_alpha, logger=logger
    )
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Total DiT parameters: {total_params:,}")
    logger.info(f"Trainable (LoRA) parameters: {trainable_params:,} "
                f"({100.0 * trainable_params / total_params:.2f}%)")

    # -------------------------------------------------------------------------
    # 5. Register gate hooks for sparsity loss
    # -------------------------------------------------------------------------
    gate_activations, hook_handles = register_gate_hooks(model)
    logger.info(f"Registered {len(hook_handles)} gate hooks on DiTBlocks.")

    # -------------------------------------------------------------------------
    # 6. Setup EMA, DDP, diffusion, VAE
    # -------------------------------------------------------------------------
    ema = deepcopy(model).to(device)
    requires_grad(ema, False)
    model = DDP(model.to(device), device_ids=[rank])

    diffusion = create_diffusion(timestep_respacing="")  # 1000 steps, linear schedule
    vae = AutoencoderKL.from_pretrained(f"stabilityai/sd-vae-ft-{args.vae}").to(device)

    # -------------------------------------------------------------------------
    # 7. Optimizer — only LoRA parameters
    # -------------------------------------------------------------------------
    opt = torch.optim.AdamW(lora_params, lr=args.lr, weight_decay=args.weight_decay)
    logger.info(f"Optimizer: AdamW, lr={args.lr}, weight_decay={args.weight_decay}")
    logger.info(f"Sparsity config: lambda_sparse={args.lambda_sparse}")

    # -------------------------------------------------------------------------
    # 8. Setup data
    # -------------------------------------------------------------------------
    transform = transforms.Compose([
        transforms.Lambda(lambda pil_image: center_crop_arr(pil_image, args.image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True)
    ])
    dataset = ImageFolder(args.data_path, transform=transform)
    sampler = DistributedSampler(
        dataset,
        num_replicas=dist.get_world_size(),
        rank=rank,
        shuffle=True,
        seed=args.global_seed
    )
    loader = DataLoader(
        dataset,
        batch_size=int(args.global_batch_size // dist.get_world_size()),
        shuffle=False,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True
    )
    logger.info(f"Dataset contains {len(dataset):,} images ({args.data_path})")

    # -------------------------------------------------------------------------
    # 9. Prepare for training
    # -------------------------------------------------------------------------
    update_ema(ema, model.module, decay=0)  # Sync EMA with initial model
    model.train()
    ema.eval()

    train_steps = 0
    log_steps = 0
    running_loss = 0
    running_diffusion_loss = 0
    running_sparse_loss = 0
    start_time = time()

    # -------------------------------------------------------------------------
    # 10. Training loop
    # -------------------------------------------------------------------------
    logger.info(f"Training for {args.epochs} epochs...")
    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        logger.info(f"Beginning epoch {epoch}...")
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            with torch.no_grad():
                # Map input images to latent space + normalize latents
                x = vae.encode(x).latent_dist.sample().mul_(0.18215)

            t = torch.randint(0, diffusion.num_timesteps, (x.shape[0],), device=device)
            model_kwargs = dict(y=y)

            # ---- Forward pass (hooks will populate gate_activations) ----
            gate_activations.clear()
            loss_dict = diffusion.training_losses(model, x, t, model_kwargs)
            diffusion_loss = loss_dict["loss"].mean()

            # ---- Gate sparsity loss ----
            sparse_loss = compute_gate_sparsity_loss(gate_activations)

            # ---- Total loss ----
            total_loss = diffusion_loss + args.lambda_sparse * sparse_loss

            # ---- Backward + step (only LoRA params have grad) ----
            opt.zero_grad()
            total_loss.backward()
            opt.step()
            update_ema(ema, model.module)

            # ---- Logging ----
            running_loss += total_loss.item()
            running_diffusion_loss += diffusion_loss.item()
            running_sparse_loss += sparse_loss.item()
            log_steps += 1
            train_steps += 1

            if train_steps % args.log_every == 0:
                torch.cuda.synchronize()
                end_time = time()
                steps_per_sec = log_steps / (end_time - start_time)

                avg_loss = torch.tensor(running_loss / log_steps, device=device)
                avg_diff = torch.tensor(running_diffusion_loss / log_steps, device=device)
                avg_spar = torch.tensor(running_sparse_loss / log_steps, device=device)
                dist.all_reduce(avg_loss, op=dist.ReduceOp.SUM)
                dist.all_reduce(avg_diff, op=dist.ReduceOp.SUM)
                dist.all_reduce(avg_spar, op=dist.ReduceOp.SUM)
                avg_loss = avg_loss.item() / dist.get_world_size()
                avg_diff = avg_diff.item() / dist.get_world_size()
                avg_spar = avg_spar.item() / dist.get_world_size()

                # Gate sparsity statistics (computed on rank 0 only to save time)
                gate_stats = compute_gate_sparsity_stats(gate_activations)

                logger.info(
                    f"(step={train_steps:07d}) "
                    f"Total Loss: {avg_loss:.4f}, "
                    f"Diffusion Loss: {avg_diff:.4f}, "
                    f"Sparse Loss: {avg_spar:.4f} (λ={args.lambda_sparse}), "
                    f"Gate |mean|: {gate_stats['mean_abs']:.4f}, "
                    f"Gate near-zero%: {gate_stats['frac_near_zero']:.2%}, "
                    f"Steps/Sec: {steps_per_sec:.2f}"
                )

                running_loss = 0
                running_diffusion_loss = 0
                running_sparse_loss = 0
                log_steps = 0
                start_time = time()

            # ---- Save checkpoint (LoRA weights only) ----
            if train_steps % args.ckpt_every == 0 and train_steps > 0:
                if rank == 0:
                    checkpoint = {
                        "lora": get_lora_state_dict(model.module),
                        "ema": ema.state_dict(),
                        "opt": opt.state_dict(),
                        "args": args,
                        "train_steps": train_steps,
                    }
                    checkpoint_path = f"{checkpoint_dir}/{train_steps:07d}.pt"
                    torch.save(checkpoint, checkpoint_path)
                    logger.info(f"Saved checkpoint to {checkpoint_path}")
                dist.barrier()

    model.eval()
    logger.info("Done!")
    cleanup()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="LoRA fine-tuning of DiT with gate sparsity regularization."
    )

    # Data & model
    parser.add_argument("--data-path", type=str, required=True,
                        help="Path to ImageFolder-style training dataset.")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--model", type=str, choices=list(DiT_models.keys()), default="DiT-XL/2")
    parser.add_argument("--image-size", type=int, choices=[256, 512], default=256)
    parser.add_argument("--num-classes", type=int, default=1000)
    parser.add_argument("--vae", type=str, choices=["ema", "mse"], default="ema")

    # Pretrained checkpoint
    parser.add_argument("--ckpt", type=str, default=None,
                        help="Path to a pretrained DiT checkpoint (.pt). "
                             "If not provided, starts from random init (not recommended).")

    # LoRA hyperparameters
    parser.add_argument("--lora-rank", type=int, default=8,
                        help="Rank r of the LoRA decomposition.")
    parser.add_argument("--lora-alpha", type=float, default=16.0,
                        help="LoRA scaling factor alpha. Effective scaling = alpha / rank.")

    # Sparsity hyperparameters
    parser.add_argument("--lambda-sparse", type=float, default=0.01,
                        help="Weight of L1 gate sparsity loss. "
                             "Higher = more aggressive sparsification.")

    # Training
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--global-batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4,
                        help="Learning rate for LoRA parameters.")
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--global-seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--ckpt-every", type=int, default=10_000)

    args = parser.parse_args()
    main(args)
