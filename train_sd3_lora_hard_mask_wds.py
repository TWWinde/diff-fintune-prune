"""
LoRA fine-tuning of SD3 Medium with LEARNABLE HARD MASKS using WebDataset (for CC3M/CC12M).

Key features of this WDS version:
1. Data loading: Uses 'webdataset' to stream .tar files.
2. Text conditioning: Real-time CLIP/T5 encoding (no class cache).
3. MMDiT: Same LoRA + Hard Mask logic as the ImageNet version.

torchrun --nnodes=1 --nproc_per_node=4 train_sd3_lora_hard_mask_wds.py     --data-path "/scratch/fs201038/wt93384/data/cc3m/cc3m-train-{0000..0575}.tar"     --sd3-path /scratch/fs201038/wt93384/models/sd3-medium     --image-size 512     --global-batch-size 32     --lora-rank 8     --lambda-sparse 0.1     --lr 5e-4     --mask-lr 1e-2
torchrun --nnodes=1 --nproc_per_node=4 train_sd3_lora_hard_mask_wds.py \
  --data-mode local \
  --local-dataset-dir /scratch/fs201038/wt93384/projects/DiT/data/generated_dataset_512 \
  --sd3-path /scratch/fs201038/wt93384/models/sd3-medium \
  --image-size 512 \
  --global-batch-size 32
"""

import torch
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
import webdataset as wds
from torchvision import transforms
from torchvision.utils import save_image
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
import io
import csv

from diffusers import StableDiffusion3Pipeline, SD3Transformer2DModel
from diffusers.models.normalization import AdaLayerNormZero, AdaLayerNormZeroSingle

EVAL_PROMPTS = [
    "a breathtaking mountain landscape at sunrise, fog, volumetric lighting, ultra realistic, 4k, wide angle, cinematic",
    "a futuristic city at night, neon lights, cyberpunk style, rain reflections, cinematic lighting, ultra detailed, 4k",
    "a portrait of a woman, oil painting, brush strokes, classical art style, soft lighting, highly detailed",
    "anime girl, long hair, soft lighting, detailed eyes, vibrant colors, high quality illustration",
]


# --------------------------------------------------------------------------- #
#  WebDataset Pipeline                                                         #
# --------------------------------------------------------------------------- #

def filter_no_caption(sample):
    """Skip samples that don't have a valid caption string."""
    return "txt" in sample and isinstance(sample["txt"], (str, bytes))

def preprocess_wds(sample, transform, image_key="jpg", text_key="txt"):
    """Decode image and text from wds sample."""
    try:
        # Decode image
        image_data = sample[image_key]
        image = Image.open(io.BytesIO(image_data)).convert("RGB")
        image = transform(image)
        
        # Decode caption
        caption = sample[text_key]
        if isinstance(caption, bytes):
            caption = caption.decode("utf-8")
        
        return image, caption
    except Exception as e:
        return None

import braceexpand

def build_wds_loader(url_pattern, batch_size, transform, world_size, rank, num_workers=4):
    """
    Build a WebDataset loader using DataPipeline to avoid internal checks.
    """
    all_urls = list(braceexpand.braceexpand(url_pattern))
    my_urls = all_urls[rank::world_size]
    
    # Use DataPipeline to explicitly control the sequence and avoid hidden splitters
    dataset = wds.DataPipeline(
        wds.ResampledShards(my_urls),
        wds.split_by_worker,
        wds.tarfile_to_samples(),
        wds.select(filter_no_caption),
        wds.map(lambda x: preprocess_wds(x, transform)),
        wds.select(lambda x: x is not None),
        wds.shuffle(1000),
        wds.batched(batch_size, partial=False)
    )
    
    loader = DataLoader(
        dataset, 
        batch_size=None,
        num_workers=num_workers,
        pin_memory=True
    )
    return loader

class LocalPairDataset(torch.utils.data.IterableDataset):
    """Infinite iterable dataset from local metadata.csv + images/."""
    def __init__(self, dataset_dir, transform, world_size, rank):
        super().__init__()
        self.dataset_dir = dataset_dir
        self.transform = transform
        self.world_size = world_size
        self.rank = rank
        self.samples = self._load_samples()
        if len(self.samples) == 0:
            raise ValueError(f"No samples found in local dataset: {dataset_dir}")

    def _load_samples(self):
        csv_path = os.path.join(self.dataset_dir, "metadata.csv")
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"metadata.csv not found under: {self.dataset_dir}")
        samples = []
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rel_path = row.get("image_relpath", "")
                prompt = row.get("prompt", "")
                img_path = os.path.join(self.dataset_dir, rel_path)
                if rel_path and prompt and os.path.exists(img_path):
                    samples.append((img_path, prompt))
        return samples

    def __iter__(self):
        idx = self.rank
        n = len(self.samples)
        while True:
            img_path, prompt = self.samples[idx % n]
            try:
                image = Image.open(img_path).convert("RGB")
                image = self.transform(image)
                yield image, prompt
            except Exception:
                pass
            idx += self.world_size

def build_local_loader(dataset_dir, batch_size, transform, world_size, rank, num_workers=4):
    dataset = LocalPairDataset(dataset_dir, transform, world_size, rank)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    return loader


# --------------------------------------------------------------------------- #
#  Model Logic (LoRA + Mask) - Same as previous version                        #
# --------------------------------------------------------------------------- #

class LoRALinear(nn.Module):
    def __init__(self, original_linear: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.original_linear = original_linear
        for p in self.original_linear.parameters():
            p.requires_grad = False
        self.r, self.scaling = r, alpha / r
        ref = original_linear.weight
        self.lora_A = nn.Parameter(torch.empty(r, original_linear.in_features, device=ref.device, dtype=ref.dtype))
        self.lora_B = nn.Parameter(torch.zeros(original_linear.out_features, r, device=ref.device, dtype=ref.dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    @property
    def out_features(self): return self.original_linear.out_features
    @property
    def in_features(self): return self.original_linear.in_features

    def forward(self, x):
        return self.original_linear(x) + (x @ self.lora_A.T @ self.lora_B.T) * self.scaling

class LearnableGateMask(nn.Module):
    def __init__(self, hidden_size: int, init_value: float = 5.0, threshold: float = 0.01):
        super().__init__()
        self.threshold = threshold
        self.mask_scores = nn.Parameter(torch.full((hidden_size,), init_value))

    def get_mask(self):
        soft = torch.sigmoid(self.mask_scores)
        return (soft >= self.threshold).float() - soft.detach() + soft

    def get_soft(self): 
        return torch.sigmoid(self.mask_scores)

    def get_stats(self):
        with torch.no_grad():
            s = self.get_soft()
            return {"alive": (s >= self.threshold).float().sum().item(), "total": self.mask_scores.numel()}

def _out_features_is_six_way(m):
    return hasattr(m, "linear") and m.linear.out_features % 6 == 0

def inject_lora_sd3(transformer, lora_rank, lora_alpha, logger):
    params = []
    for block in transformer.transformer_blocks:
        # 1) adaLN modulation linears
        for norm_name in ["norm1", "norm1_context"]:
            if hasattr(block, norm_name):
                norm = getattr(block, norm_name)
                if hasattr(norm, "linear") and not isinstance(norm.linear, LoRALinear):
                    orig = norm.linear
                    norm.linear = LoRALinear(orig, r=lora_rank, alpha=lora_alpha)
                    params.extend([norm.linear.lora_A, norm.linear.lora_B])

        # 2) Attention output projection (image stream)
        if hasattr(block, "attn") and hasattr(block.attn, "to_out") and block.attn.to_out is not None:
            if len(block.attn.to_out) > 0 and isinstance(block.attn.to_out[0], nn.Linear):
                orig = block.attn.to_out[0]
                if not isinstance(orig, LoRALinear):
                    block.attn.to_out[0] = LoRALinear(orig, r=lora_rank, alpha=lora_alpha)
                    params.extend([block.attn.to_out[0].lora_A, block.attn.to_out[0].lora_B])

        # 3) Attention output projection (text/context stream, if present)
        if hasattr(block, "attn") and hasattr(block.attn, "to_add_out") and isinstance(block.attn.to_add_out, nn.Linear):
            orig = block.attn.to_add_out
            if not isinstance(orig, LoRALinear):
                block.attn.to_add_out = LoRALinear(orig, r=lora_rank, alpha=lora_alpha)
                params.extend([block.attn.to_add_out.lora_A, block.attn.to_add_out.lora_B])

        # 4) MLP output projection (image stream)
        if hasattr(block, "ff") and hasattr(block.ff, "net") and len(block.ff.net) > 2 and isinstance(block.ff.net[2], nn.Linear):
            orig = block.ff.net[2]
            if not isinstance(orig, LoRALinear):
                block.ff.net[2] = LoRALinear(orig, r=lora_rank, alpha=lora_alpha)
                params.extend([block.ff.net[2].lora_A, block.ff.net[2].lora_B])

        # 5) MLP output projection (text/context stream, if present)
        if hasattr(block, "ff_context") and block.ff_context is not None and hasattr(block.ff_context, "net") and len(block.ff_context.net) > 2 and isinstance(block.ff_context.net[2], nn.Linear):
            orig = block.ff_context.net[2]
            if not isinstance(orig, LoRALinear):
                block.ff_context.net[2] = LoRALinear(orig, r=lora_rank, alpha=lora_alpha)
                params.extend([block.ff_context.net[2].lora_A, block.ff_context.net[2].lora_B])
    logger.info(f"LoRA injected. Trainable params: {sum(p.numel() for p in params):,}")
    return params

def create_gate_masks_sd3(transformer, init_value=5.0, threshold=0.01, device="cpu"):
    mask_dict, params = {}, []
    for i, block in enumerate(transformer.transformer_blocks):
        entry = {}
        for name, key in [("norm1", "img"), ("norm1_context", "txt")]:
            m = getattr(block, name, None)
            if m and _out_features_is_six_way(m):
                d = m.linear.out_features // 6
                m_msa = LearnableGateMask(d, init_value, threshold).to(device)
                m_mlp = LearnableGateMask(d, init_value, threshold).to(device)
                entry[f"{key}_msa"], entry[f"{key}_mlp"] = m_msa, m_mlp
                params.extend([m_msa.mask_scores, m_mlp.mask_scores])
        mask_dict[i] = entry
    return mask_dict, params

def register_mask_hooks_sd3(transformer, mask_dict, reg_state=None):
    handles = []
    def make_hook(msa_m, mlp_m, layer_idx, stream_key):
        def hook(module, inp, out):
            chunks = list(out.chunk(6, dim=-1))
            dt = chunks[2].dtype
            msa_mask = msa_m.get_mask().to(dt).unsqueeze(0)
            mlp_mask = mlp_m.get_mask().to(dt).unsqueeze(0)
            if reg_state is not None and reg_state.get("enabled", False):
                # Encourage shift -> 0 and (scale + 1) -> 0 (i.e., scale -> -1)
                shift_loss = chunks[0].float().pow(2).mean() + chunks[3].float().pow(2).mean()
                scale_loss = (chunks[1].float() + 1.0).pow(2).mean() + (chunks[4].float() + 1.0).pow(2).mean()
                reg_state["losses"].append(shift_loss + scale_loss)
            if reg_state is not None and reg_state.get("collect_ss_stats", False):
                eps = reg_state.get("ss_zero_eps", 1e-3)
                shift_msa_zero = (chunks[0].float().abs().mean(dim=0) < eps)
                scale_msa_zero = ((chunks[1].float() + 1.0).abs().mean(dim=0) < eps)
                shift_mlp_zero = (chunks[3].float().abs().mean(dim=0) < eps)
                scale_mlp_zero = ((chunks[4].float() + 1.0).abs().mean(dim=0) < eps)
                reg_state["ss_records"].append(
                    {
                        "layer_idx": layer_idx,
                        "stream": stream_key,
                        "total": int(shift_msa_zero.numel()),
                        "shift_zero_msa": int(shift_msa_zero.sum().item()),
                        "scale_zero_msa": int(scale_msa_zero.sum().item()),
                        "both_zero_msa": int((shift_msa_zero & scale_msa_zero).sum().item()),
                        "shift_zero_mlp": int(shift_mlp_zero.sum().item()),
                        "scale_zero_mlp": int(scale_mlp_zero.sum().item()),
                        "both_zero_mlp": int((shift_mlp_zero & scale_mlp_zero).sum().item()),
                    }
                )
            # Apply the same channel mask to shift/scale/gate.
            chunks[0] = chunks[0] * msa_mask
            chunks[1] = chunks[1] * msa_mask
            chunks[2] = chunks[2] * msa_mask
            chunks[3] = chunks[3] * mlp_mask
            chunks[4] = chunks[4] * mlp_mask
            chunks[5] = chunks[5] * mlp_mask
            return torch.cat(chunks, dim=-1)
        return hook
    for i, block in enumerate(transformer.transformer_blocks):
        e = mask_dict.get(i, {})
        if "img_msa" in e: handles.append(block.norm1.linear.register_forward_hook(make_hook(e["img_msa"], e["img_mlp"], i, "img")))
        if "txt_msa" in e: handles.append(block.norm1_context.linear.register_forward_hook(make_hook(e["txt_msa"], e["txt_mlp"], i, "txt")))
    return handles

# --------------------------------------------------------------------------- #
#  Text Encoding (Real-time)                                                   #
# --------------------------------------------------------------------------- #

@torch.no_grad()
def encode_prompts(prompts, text_encoders, tokenizers, device):
    """Encode a batch of prompts (list of strings) in real-time."""
    enc1, enc2, enc3 = text_encoders
    tok1, tok2, tok3 = tokenizers
    
    # CLIP-L
    i1 = tok1(prompts, padding="max_length", max_length=77, truncation=True, return_tensors="pt").to(device)
    o1 = enc1(**i1, output_hidden_states=True)
    emb1, pool1 = o1.hidden_states[-2], o1[0]
    
    # CLIP-G
    i2 = tok2(prompts, padding="max_length", max_length=77, truncation=True, return_tensors="pt").to(device)
    o2 = enc2(**i2, output_hidden_states=True)
    emb2, pool2 = o2.hidden_states[-2], o2[0]
    
    # T5
    i3 = tok3(prompts, padding="max_length", max_length=256, truncation=True, return_tensors="pt").to(device)
    o3 = enc3(**i3, output_hidden_states=True)
    emb3 = o3.hidden_states[-1]
    
    # SD3 MMDiT formatting
    clip_emb = torch.cat([emb1, emb2], dim=-1)
    clip_emb = F.pad(clip_emb, (0, emb3.shape[-1] - clip_emb.shape[-1]))
    prompt_emb = torch.cat([clip_emb, emb3], dim=1)
    pooled = torch.cat([pool1, pool2], dim=-1)
    return prompt_emb, pooled

def flow_matching_loss(transformer, latents, timesteps, prompt_emb, pooled_emb):
    bsz = latents.shape[0]
    eps = torch.randn_like(latents)
    t_exp = timesteps[:, None, None, None]
    z_t = (1.0 - t_exp) * latents + t_exp * eps
    v_gt = eps - latents
    v_pred = transformer(hidden_states=z_t, timestep=(timesteps*1000).long(), 
                         encoder_hidden_states=prompt_emb, pooled_projections=pooled_emb, return_dict=False)[0]
    return F.mse_loss(v_pred.float(), v_gt.float())

# --------------------------------------------------------------------------- #
#  Misc                                                                        #
# --------------------------------------------------------------------------- #

def compute_mask_stats(mask_dict):
    alive, total = 0, 0
    for e in mask_dict.values():
        for m in e.values():
            s = m.get_stats()
            alive += s["alive"]; total += s["total"]
    return (1 - alive / max(total, 1)) * 100

def compute_gate_zero_sparsity(mask_dict):
    """Compute gate-zero sparsity caused by hard masking."""
    stats = {
        "all": {"zero": 0.0, "total": 0.0},
        "img": {"zero": 0.0, "total": 0.0},
        "txt": {"zero": 0.0, "total": 0.0},
        "img_msa": {"zero": 0.0, "total": 0.0},
        "img_mlp": {"zero": 0.0, "total": 0.0},
        "txt_msa": {"zero": 0.0, "total": 0.0},
        "txt_mlp": {"zero": 0.0, "total": 0.0},
    }
    for entry in mask_dict.values():
        for name, m in entry.items():
            s = m.get_stats()
            alive = float(s["alive"])
            total = float(s["total"])
            zero = total - alive
            stats["all"]["zero"] += zero
            stats["all"]["total"] += total
            stats[name]["zero"] += zero
            stats[name]["total"] += total
            if name.startswith("img_"):
                stats["img"]["zero"] += zero
                stats["img"]["total"] += total
            elif name.startswith("txt_"):
                stats["txt"]["zero"] += zero
                stats["txt"]["total"] += total

    result = {}
    for k, v in stats.items():
        result[k] = 100.0 * v["zero"] / max(v["total"], 1.0)
    return result

@torch.no_grad()
def compute_structural_prunable_sparsity(transformer_module, mask_dict):
    """
    Estimate parameter sparsity induced by gate zeros.
    Maps gate zeros to removable output rows of:
      - img_msa -> block.attn.to_out[0]
      - img_mlp -> block.ff.net[2]
      - txt_msa -> block.attn.to_add_out
      - txt_mlp -> block.ff_context.net[2]
    """
    candidate_total = 0
    candidate_prunable = 0

    for i, block in enumerate(transformer_module.transformer_blocks):
        entry = mask_dict.get(i, {})
        if not entry:
            continue

        def _count_linear(linear, zero_channels):
            if linear is None:
                return 0, 0
            base = linear.original_linear if isinstance(linear, LoRALinear) else linear
            total = base.weight.numel() + (base.bias.numel() if base.bias is not None else 0)
            prunable = zero_channels * base.in_features
            if base.bias is not None:
                prunable += zero_channels
            prunable = min(prunable, total)
            return total, prunable

        if "img_msa" in entry:
            s = entry["img_msa"].get_stats()
            zero = int(s["total"] - s["alive"])
            linear = block.attn.to_out[0] if getattr(block.attn, "to_out", None) is not None else None
            t, p = _count_linear(linear, zero)
            candidate_total += t
            candidate_prunable += p

        if "img_mlp" in entry:
            s = entry["img_mlp"].get_stats()
            zero = int(s["total"] - s["alive"])
            linear = block.ff.net[2] if hasattr(block, "ff") and hasattr(block.ff, "net") and len(block.ff.net) > 2 else None
            t, p = _count_linear(linear, zero)
            candidate_total += t
            candidate_prunable += p

        if "txt_msa" in entry:
            s = entry["txt_msa"].get_stats()
            zero = int(s["total"] - s["alive"])
            linear = getattr(block.attn, "to_add_out", None)
            t, p = _count_linear(linear, zero)
            candidate_total += t
            candidate_prunable += p

        if "txt_mlp" in entry and getattr(block, "ff_context", None) is not None:
            s = entry["txt_mlp"].get_stats()
            zero = int(s["total"] - s["alive"])
            linear = block.ff_context.net[2] if hasattr(block.ff_context, "net") and len(block.ff_context.net) > 2 else None
            t, p = _count_linear(linear, zero)
            candidate_total += t
            candidate_prunable += p

    transformer_total = sum(p.numel() for p in transformer_module.parameters())
    candidate_pct = 100.0 * candidate_prunable / max(candidate_total, 1)
    transformer_pct = 100.0 * candidate_prunable / max(transformer_total, 1)
    return {
        "candidate_total": candidate_total,
        "candidate_prunable": candidate_prunable,
        "candidate_pct": candidate_pct,
        "transformer_pct": transformer_pct,
    }

@torch.no_grad()
def compute_shift_scale_sparsity_and_structural(transformer_module, ss_records):
    """
    Compute:
      1) sparsity of shift~0 and (scale+1)~0 from current step records
      2) induced structural sparsity by pruning input columns when both are near zero
    """
    if not ss_records:
        return {
            "shift_zero_pct": 0.0,
            "scale_plus_one_zero_pct": 0.0,
            "both_zero_pct": 0.0,
            "struct_candidate_pct": 0.0,
            "struct_model_pct": 0.0,
        }

    total_channels = 0
    shift_zero = 0
    scale_zero = 0
    both_zero = 0

    candidate_total = 0
    candidate_prunable = 0

    def _prune_cols_stats(linear, zero_cols):
        if linear is None:
            return 0, 0
        base = linear.original_linear if isinstance(linear, LoRALinear) else linear
        total = base.weight.numel()
        prunable = min(total, int(zero_cols) * int(base.out_features))
        return total, prunable

    for rec in ss_records:
        n = rec["total"]
        total_channels += 2 * n  # msa + mlp channels
        shift_zero += rec["shift_zero_msa"] + rec["shift_zero_mlp"]
        scale_zero += rec["scale_zero_msa"] + rec["scale_zero_mlp"]
        both_zero += rec["both_zero_msa"] + rec["both_zero_mlp"]

        block = transformer_module.transformer_blocks[rec["layer_idx"]]
        if rec["stream"] == "img":
            # msa modulation affects attention query projection input columns
            t, p = _prune_cols_stats(getattr(block.attn, "to_q", None), rec["both_zero_msa"])
            candidate_total += t
            candidate_prunable += p
            # mlp modulation affects ff first projection input columns
            ff_in = block.ff.net[0].proj if hasattr(block.ff, "net") and len(block.ff.net) > 0 and hasattr(block.ff.net[0], "proj") else None
            t, p = _prune_cols_stats(ff_in, rec["both_zero_mlp"])
            candidate_total += t
            candidate_prunable += p
        else:
            # text stream uses added q projection in SD3 joint attention
            t, p = _prune_cols_stats(getattr(block.attn, "add_q_proj", None), rec["both_zero_msa"])
            candidate_total += t
            candidate_prunable += p
            # text ff_context first projection input columns
            ffc = getattr(block, "ff_context", None)
            ffc_in = ffc.net[0].proj if ffc is not None and hasattr(ffc, "net") and len(ffc.net) > 0 and hasattr(ffc.net[0], "proj") else None
            t, p = _prune_cols_stats(ffc_in, rec["both_zero_mlp"])
            candidate_total += t
            candidate_prunable += p

    transformer_total = sum(p.numel() for p in transformer_module.parameters())
    return {
        "shift_zero_pct": 100.0 * shift_zero / max(total_channels, 1),
        "scale_plus_one_zero_pct": 100.0 * scale_zero / max(total_channels, 1),
        "both_zero_pct": 100.0 * both_zero / max(total_channels, 1),
        "struct_candidate_pct": 100.0 * candidate_prunable / max(candidate_total, 1),
        "struct_model_pct": 100.0 * candidate_prunable / max(transformer_total, 1),
    }

def compute_mask_stats_per_layer(mask_dict):
    """Return per-layer sparsity percentages for detailed inspection."""
    layer_stats = OrderedDict()
    for layer_idx in sorted(mask_dict.keys()):
        layer_entry = OrderedDict()
        for name in sorted(mask_dict[layer_idx].keys()):
            s = mask_dict[layer_idx][name].get_stats()
            pruned_pct = (1.0 - s["alive"] / max(s["total"], 1)) * 100.0
            layer_entry[name] = pruned_pct
        layer_stats[layer_idx] = layer_entry
    return layer_stats

@torch.no_grad()
def enforce_max_prune_ratio(mask_dict, max_prune_ratio_img=0.5, max_prune_ratio_txt=0.8):
    """Enforce per-mask maximum prune ratio by stream type (img/txt)."""
    eps = 1e-4
    for layer_entry in mask_dict.values():
        for mask_name, mask_module in layer_entry.items():
            if mask_name.startswith("img_"):
                max_prune_ratio = max_prune_ratio_img
            elif mask_name.startswith("txt_"):
                max_prune_ratio = max_prune_ratio_txt
            else:
                max_prune_ratio = max(max_prune_ratio_img, max_prune_ratio_txt)

            if max_prune_ratio >= 1.0:
                continue
            keep_ratio = max(0.0, 1.0 - max_prune_ratio)
            soft = mask_module.get_soft()
            n = soft.numel()
            if n == 0:
                continue
            min_alive = max(1, int(math.ceil(keep_ratio * n)))
            hard_alive = int((soft >= mask_module.threshold).sum().item())
            if hard_alive >= min_alive:
                continue

            topk_idx = torch.topk(soft, k=min_alive, largest=True).indices
            target_soft = min(max(mask_module.threshold + eps, eps), 1.0 - eps)
            target_score = math.log(target_soft / (1.0 - target_soft))
            mask_module.mask_scores.data[topk_idx] = torch.maximum(
                mask_module.mask_scores.data[topk_idx],
                torch.full_like(mask_module.mask_scores.data[topk_idx], target_score),
            )

@torch.no_grad()
def generate_eval_images(pipe, step, pruned_pct, model_sparse_pct, exp_dir, device, seed, infer_steps, guidance_scale, logger):
    """Generate one image for each fixed evaluation prompt and save only a merged grid."""
    pruned_tag = f"{pruned_pct:.1f}".replace(".", "p")
    model_sparse_tag = f"{model_sparse_pct:.2f}".replace(".", "p")
    generated_images = []
    for i, prompt in enumerate(EVAL_PROMPTS, start=1):
        generator = torch.Generator(device=device).manual_seed(seed + i)
        image = pipe(
            prompt=prompt,
            num_inference_steps=infer_steps,
            guidance_scale=guidance_scale,
            generator=generator,
        ).images[0]
        generated_images.append(image)

    if len(generated_images) == 4:
        w, h = generated_images[0].size
        merged = Image.new("RGB", (w * 2, h * 2))
        merged.paste(generated_images[0], (0, 0))
        merged.paste(generated_images[1], (w, 0))
        merged.paste(generated_images[2], (0, h))
        merged.paste(generated_images[3], (w, h))
        merged_path = f"{exp_dir}/sample_step_{step:06d}_pruned_{pruned_tag}_modelsp_{model_sparse_tag}_grid.png"
        merged.save(merged_path)
        logger.info(f"[Sample] Saved merged grid image to {merged_path}")

def main(args):
    dist.init_process_group("nccl")
    rank, world_size = dist.get_rank(), dist.get_world_size()
    device = rank % torch.cuda.device_count()
    torch.cuda.set_device(device)
    torch.manual_seed(args.global_seed + rank)
    if args.data_mode == "wds" and not args.data_path:
        raise ValueError("--data-path is required when --data-mode wds")
    if args.data_mode == "local" and not args.local_dataset_dir:
        raise ValueError("--local-dataset-dir is required when --data-mode local")

    # Logging
    if rank == 0:
        os.makedirs(args.results_dir, exist_ok=True)
        exp_dir = f"{args.results_dir}/{int(time())}-SD3-CC3M-r{args.lora_rank}"
        os.makedirs(exp_dir, exist_ok=True)
        logging.basicConfig(level=logging.INFO, format='%(message)s', handlers=[logging.StreamHandler(), logging.FileHandler(f"{exp_dir}/log.txt")])
        logger = logging.getLogger()
    else: logger = logging.getLogger(); logger.addHandler(logging.NullHandler())

    # Models
    logger.info("Loading SD3...")
    pipe = StableDiffusion3Pipeline.from_pretrained(args.sd3_path, torch_dtype=torch.bfloat16)
    transformer, vae = pipe.transformer.to(device), pipe.vae.to(device)
    text_encs = [pipe.text_encoder.to(device), pipe.text_encoder_2.to(device), pipe.text_encoder_3.to(device)]
    toks = [pipe.tokenizer, pipe.tokenizer_2, pipe.tokenizer_3]
    
    for m in [transformer, vae] + text_encs: m.requires_grad_(False)

    # Injection
    lora_params = inject_lora_sd3(transformer, args.lora_rank, args.lora_rank*2, logger)
    mask_dict, mask_params = create_gate_masks_sd3(transformer, init_value=args.mask_init, threshold=args.mask_threshold, device=device)
    reg_state = {
        "enabled": args.lambda_shift_scale > 0,
        "losses": [],
        "collect_ss_stats": True,
        "ss_zero_eps": args.shift_scale_zero_eps,
        "ss_records": [],
    }
    register_mask_hooks_sd3(transformer, mask_dict, reg_state=reg_state)

    ema = deepcopy(transformer).to(device).requires_grad_(False)
    transformer = DDP(transformer, device_ids=[rank])
    opt = torch.optim.AdamW([{"params": lora_params, "lr": args.lr}, {"params": mask_params, "lr": args.mask_lr}], weight_decay=args.weight_decay)

    # Data
    transform = transforms.Compose([
        transforms.Resize(args.image_size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(args.image_size),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3),
    ])
    if args.data_mode == "wds":
        loader = build_wds_loader(
            args.data_path,
            args.global_batch_size // world_size,
            transform,
            world_size,
            rank,
            num_workers=args.num_workers,
        )
    else:
        loader = build_local_loader(
            args.local_dataset_dir,
            args.global_batch_size // world_size,
            transform,
            world_size,
            rank,
            num_workers=args.num_workers,
        )

    # Train
    transformer.train()
    logger.info("Starting training...")
    if rank == 0:
        transformer.module.eval()
        baseline_pruned = compute_mask_stats(mask_dict)
        baseline_structural = compute_structural_prunable_sparsity(transformer.module, mask_dict)
        generate_eval_images(
            pipe=pipe,
            step=0,
            pruned_pct=baseline_pruned,
            model_sparse_pct=baseline_structural["transformer_pct"],
            exp_dir=exp_dir,
            device=device,
            seed=args.global_seed,
            infer_steps=args.sample_infer_steps,
            guidance_scale=args.sample_guidance_scale,
            logger=logger,
        )
        transformer.train()

    for step, (x, prompts) in enumerate(loader):
        if step >= args.max_steps:
            break

        x = x.to(device, dtype=torch.bfloat16)
        with torch.no_grad():
            latents = vae.encode(x).latent_dist.sample() * 1.5305
            p_emb, pool_emb = encode_prompts(prompts, text_encs, toks, device)
            p_emb, pool_emb = p_emb.to(torch.bfloat16), pool_emb.to(torch.bfloat16)

        t = torch.rand(x.shape[0], device=device, dtype=torch.bfloat16)
        reg_state["losses"].clear()
        reg_state["ss_records"].clear()
        diff_loss = flow_matching_loss(transformer, latents, t, p_emb, pool_emb)
        mask_loss = sum(m.get_soft().mean() for e in mask_dict.values() for m in e.values()) / len(mask_params)
        if reg_state["enabled"] and len(reg_state["losses"]) > 0:
            shift_scale_loss = torch.stack(reg_state["losses"]).mean()
        else:
            shift_scale_loss = torch.zeros((), device=device)
        lambda_sparse_now = args.lambda_sparse
        if args.lambda_zero_prob > 0:
            if world_size > 1:
                coin = torch.rand(1, device=device) if rank == 0 else torch.empty(1, device=device)
                dist.broadcast(coin, src=0)
            else:
                coin = torch.rand(1, device=device)
            if coin.item() < args.lambda_zero_prob:
                lambda_sparse_now = 0.0

        loss = diff_loss + lambda_sparse_now * mask_loss + args.lambda_shift_scale * shift_scale_loss

        opt.zero_grad(); loss.backward()
        # mask_params are not part of DDP module parameters, so sync grads manually.
        if world_size > 1:
            for p in mask_params:
                if p.grad is not None:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                    p.grad.div_(world_size)
        if args.grad_clip > 0: torch.nn.utils.clip_grad_norm_(lora_params + mask_params, args.grad_clip)
        opt.step()
        enforce_max_prune_ratio(
            mask_dict,
            max_prune_ratio_img=args.max_prune_ratio_img,
            max_prune_ratio_txt=args.max_prune_ratio_txt,
        )
        
        # EMA
        with torch.no_grad():
            for p_ema, p in zip(ema.parameters(), transformer.module.parameters()): p_ema.copy_(p_ema * 0.999 + p.data * 0.001)

        if step % args.log_every == 0:
            ms = compute_mask_stats(mask_dict)
            gate_sparse = compute_gate_zero_sparsity(mask_dict)
            structural_sparse = compute_structural_prunable_sparsity(transformer.module, mask_dict)
            ss_sparse = compute_shift_scale_sparsity_and_structural(transformer.module, reg_state["ss_records"])
            logger.info(
                f"Step {step:06d} | Loss: {loss.item():.4f} | FM: {diff_loss.item():.4f} "
                f"| SparseW: {lambda_sparse_now:.4f} | Pruned: {ms:.1f}% "
                f"| ShiftScale: {shift_scale_loss.item():.4f} "
                f"| SS0(shift/scale+1/both): {ss_sparse['shift_zero_pct']:.1f}%/{ss_sparse['scale_plus_one_zero_pct']:.1f}%/{ss_sparse['both_zero_pct']:.1f}% "
                f"| SSStruct(cand/model): {ss_sparse['struct_candidate_pct']:.1f}%/{ss_sparse['struct_model_pct']:.2f}% "
                f"| GateZero(all/img/txt): {gate_sparse['all']:.1f}%/{gate_sparse['img']:.1f}%/{gate_sparse['txt']:.1f}% "
                f"| StructPrune(cand/model): {structural_sparse['candidate_pct']:.1f}%/{structural_sparse['transformer_pct']:.2f}%"
            )

        if args.ckpt_every > 0 and step % args.ckpt_every == 0 and step > 0 and rank == 0:
            torch.save({"trainable": transformer.module.state_dict()}, f"{exp_dir}/sd3_step_{step}.pt")
            logger.info(f"Saved checkpoint at step {step}")

        if step % args.inspect_every == 0 and step > 0 and rank == 0:
            per_layer = compute_mask_stats_per_layer(mask_dict)
            logger.info(f"[Inspect] Step {step:06d} layer-wise sparsity:")
            for layer_idx, layer_entry in per_layer.items():
                details = ", ".join(f"{k}: {v:.1f}%" for k, v in layer_entry.items())
                logger.info(f"  layer {layer_idx:02d} -> {details}")

        if step % args.sample_every == 0 and step > 0 and rank == 0:
            transformer.module.eval()
            current_pruned = compute_mask_stats(mask_dict)
            current_structural = compute_structural_prunable_sparsity(transformer.module, mask_dict)
            generate_eval_images(
                pipe=pipe,
                step=step,
                pruned_pct=current_pruned,
                model_sparse_pct=current_structural["transformer_pct"],
                exp_dir=exp_dir,
                device=device,
                seed=args.global_seed,
                infer_steps=args.sample_infer_steps,
                guidance_scale=args.sample_guidance_scale,
                logger=logger,
            )
            transformer.train()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-mode", type=str, default="wds", choices=["wds", "local"], help="Data source: webdataset or local metadata dataset.")
    parser.add_argument("--data-path", type=str, default="", help="WebDataset pattern, e.g. 'data/*.tar' (used when --data-mode wds)")
    parser.add_argument("--local-dataset-dir", type=str, default="", help="Directory containing metadata.csv + images/ (used when --data-mode local)")
    parser.add_argument("--sd3-path", type=str, default="stabilityai/stable-diffusion-3-medium-diffusers")
    parser.add_argument("--results-dir", type=str, default="results_sd3_wds")
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--global-batch-size", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=100000)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--mask-lr", type=float, default=1e-2)
    parser.add_argument("--mask-init", type=float, default=5.0)
    parser.add_argument("--mask-threshold", type=float, default=0.15)
    parser.add_argument("--lambda-sparse", type=float, default=1)
    parser.add_argument("--lambda-shift-scale", type=float, default=0, help="Weight for regularizing shift->0 and scale->-1.")
    parser.add_argument("--shift-scale-zero-eps", type=float, default=1e-3, help="Threshold for counting shift~0 and (scale+1)~0 sparsity.")
    parser.add_argument("--max-prune-ratio-img", type=float, default=1, help="Image stream max prune ratio.")
    parser.add_argument("--max-prune-ratio-txt", type=float, default=1, help="Text stream max prune ratio.")
    parser.add_argument("--lambda-zero-prob", type=float, default=0.0, help="Per-step probability to set lambda_sparse to 0.")
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--ckpt-every", type=int, default=0, help="Set >0 to enable periodic checkpoint saving.")
    parser.add_argument("--inspect-every", type=int, default=50)
    parser.add_argument("--sample-every", type=int, default=100)
    parser.add_argument("--sample-infer-steps", type=int, default=28)
    parser.add_argument("--sample-guidance-scale", type=float, default=7.0)
    parser.add_argument("--global-seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=4)
    main(parser.parse_args())
