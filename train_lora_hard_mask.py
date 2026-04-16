# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
LoRA fine-tuning of DiT with LEARNABLE HARD MASKS on gate channels.

Instead of soft L1 regularization that only pushes gates *toward* zero,
this script learns a **binary mask** (0 or 1) per gate channel per block.
Channels masked to 0 are completely removed from computation.

Mechanism:
    - Each DiTBlock gets two learnable vectors: mask_scores_msa and mask_scores_mlp
      (shape: hidden_size each).
    - Forward pass:
        soft  = sigmoid(mask_scores)
        hard  = (soft > threshold).float()
        mask  = hard - soft.detach() + soft          # Straight-Through Estimator
        gate  = gate * mask
    - This means: forward uses exact 0/1 masks, but gradients flow through sigmoid.
    - Sparsity loss = mean(sigmoid(mask_scores)) across all blocks.
      Minimising this pushes scores toward -inf → sigmoid→0 → channel OFF.

All masks start "open" (scores initialised to +5, sigmoid(5) ≈ 0.993).
The sparsity loss gradually closes unneeded channels during training.

Usage:
    torchrun --nnodes=1 --nproc_per_node=4 train_lora_hard_mask.py --data-path /scratch/fs201038/wt93384/projects/compression_compensation/data/val --ckpt pretrained_models/DiT-XL-2-256x256.pt --model DiT-XL/2 --lambda-sparse 0.3 --lora-rank 8 --lora-alpha 16 --lr 5e-4 --mask-lr 1e-2 --mask-init 5.0 --epochs 100 --global-batch-size 256 --log-every 50 --ckpt-every 5000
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
from torchvision.utils import save_image

from models import DiT_models
from diffusion import create_diffusion
from diffusers.models import AutoencoderKL


#################################################################################
#                              LoRA Linear Layer                                #
#################################################################################

class LoRALinear(nn.Module):
    """
    Wraps a frozen nn.Linear with a low-rank residual:
        y = W_frozen @ x + (B @ A @ x) * (alpha / r)
    Only A and B are trainable.
    """
    def __init__(self, original_linear: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.original_linear = original_linear
        for p in self.original_linear.parameters():
            p.requires_grad = False

        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r

        in_features = original_linear.in_features
        out_features = original_linear.out_features

        self.lora_A = nn.Parameter(torch.empty(r, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        base_out = self.original_linear(x)
        lora_out = (x @ self.lora_A.T @ self.lora_B.T) * self.scaling
        return base_out + lora_out


#################################################################################
#                          Learnable Hard Mask Module                           #
#################################################################################

class LearnableGateMask(nn.Module):
    """
    Holds learnable mask scores for gate_msa and gate_mlp of ONE DiTBlock.

    Each score goes through sigmoid to produce a probability in [0,1].
    During forward, a hard 0/1 mask is applied via Straight-Through Estimator (STE).

    Args:
        hidden_size: dimension of the gate vector (= model hidden_size).
        init_value:  initial score value. sigmoid(5)≈0.993, so all channels start ON.
        threshold:   hard threshold for binarisation. Default 0.1.
    """
    def __init__(self, hidden_size: int, init_value: float = 5.0, threshold: float = 0.1):
        super().__init__()
        self.threshold = threshold
        # One score per channel, for gate_msa and gate_mlp respectively
        self.mask_scores_msa = nn.Parameter(torch.full((hidden_size,), init_value))
        self.mask_scores_mlp = nn.Parameter(torch.full((hidden_size,), init_value))

    def get_masks(self):
        """
        Returns (mask_msa, mask_mlp), each of shape (hidden_size,).
        Forward uses hard 0/1, backward flows through sigmoid via STE.
        """
        soft_msa = torch.sigmoid(self.mask_scores_msa)
        soft_mlp = torch.sigmoid(self.mask_scores_mlp)

        hard_msa = (soft_msa >= self.threshold).float()
        hard_mlp = (soft_mlp >= self.threshold).float()

        # Straight-Through Estimator: forward uses hard, backward uses soft
        mask_msa = hard_msa - soft_msa.detach() + soft_msa
        mask_mlp = hard_mlp - soft_mlp.detach() + soft_mlp

        return mask_msa, mask_mlp

    def get_soft_masks(self):
        """Return sigmoid(scores) without STE — used for the sparsity loss."""
        return torch.sigmoid(self.mask_scores_msa), torch.sigmoid(self.mask_scores_mlp)

    def get_stats(self):
        """Return monitoring statistics."""
        with torch.no_grad():
            soft_msa = torch.sigmoid(self.mask_scores_msa)
            soft_mlp = torch.sigmoid(self.mask_scores_mlp)
            hard_msa = (soft_msa >= self.threshold).float()
            hard_mlp = (soft_mlp >= self.threshold).float()
        return {
            "msa_channels_alive": hard_msa.sum().item(),
            "mlp_channels_alive": hard_mlp.sum().item(),
            "msa_soft_mean": soft_msa.mean().item(),
            "mlp_soft_mean": soft_mlp.mean().item(),
        }


#################################################################################
#                    Model Setup: LoRA + Mask Injection + Hooks                  #
#################################################################################

def inject_lora_into_model(model, lora_rank, lora_alpha, logger):
    """Replace adaLN_modulation Linear layers with LoRA wrappers."""
    lora_params = []
    count = 0

    for i, block in enumerate(model.blocks):
        original_linear = block.adaLN_modulation[1]
        lora_linear = LoRALinear(original_linear, r=lora_rank, alpha=lora_alpha)
        block.adaLN_modulation[1] = lora_linear
        lora_params.extend([lora_linear.lora_A, lora_linear.lora_B])
        count += 1

    # Final layer
    original_linear = model.final_layer.adaLN_modulation[1]
    lora_linear = LoRALinear(original_linear, r=lora_rank, alpha=lora_alpha)
    model.final_layer.adaLN_modulation[1] = lora_linear
    lora_params.extend([lora_linear.lora_A, lora_linear.lora_B])
    count += 1

    total_lora = sum(p.numel() for p in lora_params)
    logger.info(f"Injected LoRA (r={lora_rank}, alpha={lora_alpha}) into {count} layers.")
    logger.info(f"Total LoRA parameters: {total_lora:,}")
    return lora_params


def create_gate_masks(model, hidden_size, init_value=5.0, threshold=0.05, device="cpu"):
    """
    Create a LearnableGateMask for each DiTBlock and return
    the list of mask modules + all mask parameters.
    """
    mask_modules = nn.ModuleList()
    mask_params = []

    for block in model.blocks:
        mask = LearnableGateMask(hidden_size, init_value=init_value, threshold=threshold)
        mask_modules.append(mask)
        mask_params.extend([mask.mask_scores_msa, mask.mask_scores_mlp])

    mask_modules = mask_modules.to(device)
    total = sum(p.numel() for p in mask_params)
    return mask_modules, mask_params


def register_mask_hooks(model, mask_modules):
    """
    Register forward hooks on each DiTBlock.adaLN_modulation.
    The hook applies the hard mask to gate_msa and gate_mlp channels.

    Returns:
        hook_handles: list of handles for cleanup.
    """
    hook_handles = []

    for i, block in enumerate(model.blocks):
        mask_mod = mask_modules[i]

        def make_hook(mask_module):
            def hook_fn(module, input, output):
                # output: (B, 6 * hidden_size)
                # Chunk: shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp
                chunks = list(output.chunk(6, dim=1))
                mask_msa, mask_mlp = mask_module.get_masks()

                # Apply masks to gate channels
                chunks[2] = chunks[2] * mask_msa.unsqueeze(0)  # gate_msa * mask
                chunks[5] = chunks[5] * mask_mlp.unsqueeze(0)  # gate_mlp * mask

                return torch.cat(chunks, dim=1)
            return hook_fn

        h = block.adaLN_modulation.register_forward_hook(make_hook(mask_mod))
        hook_handles.append(h)

    return hook_handles


def compute_mask_sparsity_loss(mask_modules):
    """
    Sparsity loss = mean of all sigmoid(mask_scores).
    Minimising this pushes mask_scores → -inf → sigmoid → 0 → channel OFF.
    """
    total = 0.0
    count = 0
    for mask_mod in mask_modules:
        soft_msa, soft_mlp = mask_mod.get_soft_masks()
        total += soft_msa.mean() + soft_mlp.mean()
        count += 2
    return total / count


def compute_mask_stats(mask_modules, hidden_size):
    """Aggregate mask statistics across all blocks."""
    total_msa_alive = 0
    total_mlp_alive = 0
    num_blocks = len(mask_modules)

    for mask_mod in mask_modules:
        stats = mask_mod.get_stats()
        total_msa_alive += stats["msa_channels_alive"]
        total_mlp_alive += stats["mlp_channels_alive"]

    total_possible = num_blocks * hidden_size
    msa_pruned_pct = 100.0 * (1 - total_msa_alive / total_possible)
    mlp_pruned_pct = 100.0 * (1 - total_mlp_alive / total_possible)

    return {
        "msa_alive": total_msa_alive,
        "mlp_alive": total_mlp_alive,
        "msa_pruned%": msa_pruned_pct,
        "mlp_pruned%": mlp_pruned_pct,
        "total_channels": total_possible,
    }


#################################################################################
#                         State Dict Utilities                                  #
#################################################################################

def get_trainable_state_dict(model, mask_modules):
    """Extract LoRA params + mask scores for saving."""
    sd = OrderedDict()
    for name, param in model.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            sd[name] = param.data.clone()
    for i, mask_mod in enumerate(mask_modules):
        sd[f"mask_modules.{i}.mask_scores_msa"] = mask_mod.mask_scores_msa.data.clone()
        sd[f"mask_modules.{i}.mask_scores_mlp"] = mask_mod.mask_scores_mlp.data.clone()
    return sd


#################################################################################
#                             Training Helper Functions                         #
#################################################################################

@torch.no_grad()
def update_ema(ema_model, model, decay=0.9999):
    """Step the EMA model towards the current model."""
    ema_params = OrderedDict(ema_model.named_parameters())
    model_params = OrderedDict(model.named_parameters())
    for name, param in model_params.items():
        if name in ema_params:
            ema_params[name].mul_(decay).add_(param.data, alpha=1 - decay)


def requires_grad(model, flag=True):
    for p in model.parameters():
        p.requires_grad = flag


def cleanup():
    dist.destroy_process_group()


def create_logger(logging_dir):
    if dist.get_rank() == 0:
        logging.basicConfig(
            level=logging.INFO,
            format='[\033[34m%(asctime)s\033[0m] %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S',
            handlers=[logging.StreamHandler(), logging.FileHandler(f"{logging_dir}/log.txt")]
        )
        logger = logging.getLogger(__name__)
    else:
        logger = logging.getLogger(__name__)
        logger.addHandler(logging.NullHandler())
    return logger


def center_crop_arr(pil_image, image_size):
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
#                          Per-Epoch Image Sampling                             #
#################################################################################

@torch.no_grad()
def sample_images(ema_model, vae, diffusion, device, latent_size, num_classes,
                  epoch, sample_dir, cfg_scale=4.0, num_steps=50, seed=42):
    """
    Generate a grid of 4 sample images using the EMA model and save to disk.
    Called at the end of each epoch (rank 0 only).

    Args:
        cfg_scale:  Classifier-Free Guidance scale.
        num_steps:  DDIM sampling steps (50 is fast and good enough for monitoring).
        seed:       Fixed seed so images across epochs are comparable.
    """
    ema_model.eval()

    # Fixed class labels for visual consistency across epochs
    class_labels = [207, 360, 387, 88]  # golden retriever, otter, lesser panda, macaw
    n = len(class_labels)

    torch.manual_seed(seed)
    z = torch.randn(n, 4, latent_size, latent_size, device=device)
    y = torch.tensor(class_labels, device=device)

    # Classifier-free guidance: duplicate z and y with null class
    z = torch.cat([z, z], dim=0)
    y_null = torch.tensor([num_classes] * n, device=device)
    y = torch.cat([y, y_null], dim=0)
    model_kwargs = dict(y=y, cfg_scale=cfg_scale)

    # Use a fast DDIM sampler
    sample_diffusion = create_diffusion(str(num_steps))
    samples = sample_diffusion.p_sample_loop(
        ema_model.forward_with_cfg,
        z.shape, z,
        clip_denoised=False,
        model_kwargs=model_kwargs,
        progress=False,
        device=device
    )
    samples, _ = samples.chunk(2, dim=0)          # discard unconditional half
    samples = vae.decode(samples / 0.18215).sample  # decode to pixel space

    save_path = os.path.join(sample_dir, f"epoch_{epoch:04d}.png")
    save_image(samples, save_path, nrow=2, normalize=True, value_range=(-1, 1))
    return save_path


#################################################################################
#                                  Training Loop                                #
#################################################################################

def main(args):
    """
    Fine-tunes DiT with LoRA + learnable hard masks on gate channels.
    """
    assert torch.cuda.is_available(), "Training currently requires at least one GPU."

    # ---- DDP setup ----
    dist.init_process_group("nccl")
    assert args.global_batch_size % dist.get_world_size() == 0
    rank = dist.get_rank()
    device = rank % torch.cuda.device_count()
    seed = args.global_seed * dist.get_world_size() + rank
    torch.manual_seed(seed)
    torch.cuda.set_device(device)
    print(f"Starting rank={rank}, seed={seed}, world_size={dist.get_world_size()}.")

    # ---- Experiment folder ----
    if rank == 0:
        os.makedirs(args.results_dir, exist_ok=True)
        experiment_index = len(glob(f"{args.results_dir}/*"))
        model_string_name = args.model.replace("/", "-")
        experiment_dir = (
            f"{args.results_dir}/{experiment_index:03d}-{model_string_name}"
            f"-HardMask-r{args.lora_rank}-λ{args.lambda_sparse}"
        )
        checkpoint_dir = f"{experiment_dir}/checkpoints"
        sample_dir = f"{experiment_dir}/samples"
        os.makedirs(checkpoint_dir, exist_ok=True)
        os.makedirs(sample_dir, exist_ok=True)
        logger = create_logger(experiment_dir)
        logger.info(f"Experiment directory: {experiment_dir}")
    else:
        logger = create_logger(None)
        sample_dir = None  # only rank 0 saves images

    # ---- Create model & load checkpoint ----
    assert args.image_size % 8 == 0
    latent_size = args.image_size // 8
    model = DiT_models[args.model](
        input_size=latent_size,
        num_classes=args.num_classes
    )

    if args.ckpt is not None:
        ckpt = torch.load(args.ckpt, map_location="cpu")
        state_dict = ckpt.get("model", ckpt.get("ema", ckpt))
        model.load_state_dict(state_dict, strict=True)
        logger.info(f"Loaded pretrained checkpoint from {args.ckpt}")

    # Determine hidden_size from model
    hidden_size = model.pos_embed.shape[-1]
    num_blocks = len(model.blocks)
    logger.info(f"Model: {args.model}, hidden_size={hidden_size}, blocks={num_blocks}")

    # ---- Freeze all, inject LoRA ----
    requires_grad(model, False)
    lora_params = inject_lora_into_model(
        model, lora_rank=args.lora_rank, lora_alpha=args.lora_alpha, logger=logger
    )

    # ---- Create learnable masks ----
    mask_modules, mask_params = create_gate_masks(
        model, hidden_size, init_value=args.mask_init, device=device
    )
    logger.info(f"Created {len(mask_modules)} mask modules, "
                f"{sum(p.numel() for p in mask_params):,} mask parameters.")

    # ---- Register hooks ----
    hook_handles = register_mask_hooks(model, mask_modules)
    logger.info(f"Registered {len(hook_handles)} mask hooks.")

    # ---- Parameter summary ----
    total_params = sum(p.numel() for p in model.parameters())
    trainable_lora = sum(p.numel() for p in lora_params)
    trainable_mask = sum(p.numel() for p in mask_params)
    logger.info(f"Total model params:    {total_params:,}")
    logger.info(f"Trainable LoRA params: {trainable_lora:,}")
    logger.info(f"Trainable mask params: {trainable_mask:,}")
    logger.info(f"Total trainable:       {trainable_lora + trainable_mask:,} "
                f"({100.0 * (trainable_lora + trainable_mask) / total_params:.2f}%)")

    # ---- EMA, DDP, diffusion, VAE ----
    ema = deepcopy(model).to(device)
    requires_grad(ema, False)
    model = DDP(model.to(device), device_ids=[rank])

    diffusion = create_diffusion(timestep_respacing="")
    vae = AutoencoderKL.from_pretrained(f"stabilityai/sd-vae-ft-{args.vae}").to(device)

    # ---- Optimizer: LoRA params + mask params ----
    all_trainable = [
        {"params": lora_params, "lr": args.lr},
        {"params": mask_params, "lr": args.mask_lr},
    ]
    opt = torch.optim.AdamW(all_trainable, weight_decay=args.weight_decay)
    logger.info(f"Optimizer: AdamW, LoRA lr={args.lr}, Mask lr={args.mask_lr}, "
                f"weight_decay={args.weight_decay}")
    logger.info(f"Sparsity config: lambda_sparse={args.lambda_sparse}, "
                f"mask_init={args.mask_init}")

    # ---- Data ----
    transform = transforms.Compose([
        transforms.Lambda(lambda pil_image: center_crop_arr(pil_image, args.image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True)
    ])
    dataset = ImageFolder(args.data_path, transform=transform)
    sampler = DistributedSampler(
        dataset, num_replicas=dist.get_world_size(), rank=rank,
        shuffle=True, seed=args.global_seed
    )
    loader = DataLoader(
        dataset, batch_size=int(args.global_batch_size // dist.get_world_size()),
        shuffle=False, sampler=sampler, num_workers=args.num_workers,
        pin_memory=True, drop_last=True
    )
    logger.info(f"Dataset: {len(dataset):,} images ({args.data_path})")

    # ---- Training prep ----
    update_ema(ema, model.module, decay=0)
    model.train()
    ema.eval()

    train_steps = 0
    log_steps = 0
    running_loss = 0
    running_diff_loss = 0
    running_mask_loss = 0
    start_time = time()

    # ---- Training loop ----
    logger.info(f"Training for {args.epochs} epochs...")
    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        logger.info(f"Beginning epoch {epoch}...")
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            with torch.no_grad():
                x = vae.encode(x).latent_dist.sample().mul_(0.18215)

            t = torch.randint(0, diffusion.num_timesteps, (x.shape[0],), device=device)
            model_kwargs = dict(y=y)

            # ---- Forward (hooks apply hard masks automatically) ----
            loss_dict = diffusion.training_losses(model, x, t, model_kwargs)
            diffusion_loss = loss_dict["loss"].mean()

            # ---- Mask sparsity loss ----
            mask_loss = compute_mask_sparsity_loss(mask_modules)

            # ---- Total loss ----
            total_loss = diffusion_loss + args.lambda_sparse * mask_loss

            opt.zero_grad()
            total_loss.backward()
            opt.step()
            update_ema(ema, model.module)

            # ---- Logging ----
            running_loss += total_loss.item()
            running_diff_loss += diffusion_loss.item()
            running_mask_loss += mask_loss.item()
            log_steps += 1
            train_steps += 1

            if train_steps % args.log_every == 0:
                torch.cuda.synchronize()
                end_time = time()
                steps_per_sec = log_steps / (end_time - start_time)

                avg_loss = torch.tensor(running_loss / log_steps, device=device)
                avg_diff = torch.tensor(running_diff_loss / log_steps, device=device)
                avg_mask = torch.tensor(running_mask_loss / log_steps, device=device)
                dist.all_reduce(avg_loss, op=dist.ReduceOp.SUM)
                dist.all_reduce(avg_diff, op=dist.ReduceOp.SUM)
                dist.all_reduce(avg_mask, op=dist.ReduceOp.SUM)
                avg_loss = avg_loss.item() / dist.get_world_size()
                avg_diff = avg_diff.item() / dist.get_world_size()
                avg_mask = avg_mask.item() / dist.get_world_size()

                mask_stats = compute_mask_stats(mask_modules, hidden_size)

                logger.info(
                    f"(step={train_steps:07d}) "
                    f"Loss: {avg_loss:.4f}, "
                    f"Diff: {avg_diff:.4f}, "
                    f"Mask: {avg_mask:.4f} (λ={args.lambda_sparse}), "
                    f"MSA pruned: {mask_stats['msa_pruned%']:.1f}%, "
                    f"MLP pruned: {mask_stats['mlp_pruned%']:.1f}%, "
                    f"Steps/s: {steps_per_sec:.2f}"
                )

                running_loss = 0
                running_diff_loss = 0
                running_mask_loss = 0
                log_steps = 0
                start_time = time()

            # ---- Log per-block mask details periodically ----
            if train_steps % (args.log_every * 10) == 0:
                for i, mask_mod in enumerate(mask_modules):
                    s = mask_mod.get_stats()
                    logger.info(
                        f"  Block {i:2d}: "
                        f"MSA alive={s['msa_channels_alive']:.0f}/{hidden_size}, "
                        f"MLP alive={s['mlp_channels_alive']:.0f}/{hidden_size}"
                    )

            # ---- Save checkpoint ----
            if train_steps % args.ckpt_every == 0 and train_steps > 0:
                if rank == 0:
                    checkpoint = {
                        "trainable": get_trainable_state_dict(model.module, mask_modules),
                        "ema": ema.state_dict(),
                        "opt": opt.state_dict(),
                        "args": args,
                        "train_steps": train_steps,
                        "mask_stats": compute_mask_stats(mask_modules, hidden_size),
                    }
                    checkpoint_path = f"{checkpoint_dir}/{train_steps:07d}.pt"
                    torch.save(checkpoint, checkpoint_path)
                    logger.info(f"Saved checkpoint to {checkpoint_path}")
                dist.barrier()

        # ---- Sample images at end of each epoch (rank 0 only) ----
        if rank == 0:
            model.eval()
            save_path = sample_images(
                ema_model=ema,
                vae=vae,
                diffusion=diffusion,
                device=device,
                latent_size=latent_size,
                num_classes=args.num_classes,
                epoch=epoch,
                sample_dir=sample_dir,
                cfg_scale=args.sample_cfg_scale,
                num_steps=args.sample_steps,
                seed=args.global_seed,
            )
            logger.info(f"Saved sample image to {save_path}")
            model.train()
        dist.barrier()

    # ---- Final summary ----
    final_stats = compute_mask_stats(mask_modules, hidden_size)
    logger.info("=" * 60)
    logger.info("TRAINING COMPLETE — Final Mask Statistics:")
    logger.info(f"  MSA channels pruned: {final_stats['msa_pruned%']:.1f}% "
                f"({final_stats['total_channels'] - final_stats['msa_alive']:.0f}/{final_stats['total_channels']})")
    logger.info(f"  MLP channels pruned: {final_stats['mlp_pruned%']:.1f}% "
                f"({final_stats['total_channels'] - final_stats['mlp_alive']:.0f}/{final_stats['total_channels']})")
    logger.info("=" * 60)

    model.eval()
    logger.info("Done!")
    cleanup()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="DiT LoRA fine-tuning with learnable hard gate masks."
    )

    # Data & model
    parser.add_argument("--data-path", type=str, required=True)
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--model", type=str, choices=list(DiT_models.keys()), default="DiT-XL/2")
    parser.add_argument("--image-size", type=int, choices=[256, 512], default=256)
    parser.add_argument("--num-classes", type=int, default=1000)
    parser.add_argument("--vae", type=str, choices=["ema", "mse"], default="ema")

    # Pretrained checkpoint
    parser.add_argument("--ckpt", type=str, default=None)

    # LoRA
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=float, default=16.0)

    # Hard mask
    parser.add_argument("--mask-init", type=float, default=5.0,
                        help="Initial mask score. sigmoid(5)≈0.993, all channels start ON.")
    parser.add_argument("--mask-lr", type=float, default=1e-2,
                        help="Learning rate for mask scores (usually higher than LoRA lr).")

    # Sparsity
    parser.add_argument("--lambda-sparse", type=float, default=0.3,
                        help="Weight of mask sparsity loss. Controls pruning aggressiveness.")

    # Training
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--global-batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--global-seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--ckpt-every", type=int, default=5000)

    # Sampling
    parser.add_argument("--sample-steps", type=int, default=50,
                        help="DDIM steps for per-epoch sampling. 50 is a good balance.")
    parser.add_argument("--sample-cfg-scale", type=float, default=4.0,
                        help="Classifier-Free Guidance scale for sampling.")

    args = parser.parse_args()
    main(args)
