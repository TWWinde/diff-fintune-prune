import argparse
import csv
import json
import os
import random
import re
from pathlib import Path

import torch
from diffusers import StableDiffusion3Pipeline


"""
python scripts/build_prompt_image_dataset.py \
  --prompt-file data/prompts.txt \
  --out-dir data/generated_dataset_512 \
  --target-count 512 \
  --extend-existing \
  --deduplicate

torchrun --nproc_per_node=4 scripts/build_prompt_image_dataset.py \
  --prompt-file data/prompts.txt \
  --out-dir data/generated_dataset_512 \
  --target-count 512 \
  --extend-existing \
  --deduplicate \
  --device cuda

torchrun --nproc_per_node=4 scripts/build_prompt_image_dataset.py \
  --auto-generate-prompts \
  --out-dir data/generated_dataset_auto \
  --target-count 1024 \
  --device cuda \
  --extend-existing

"""

def get_dist_info():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    return rank, world_size, local_rank


def parse_prompts(prompt_file: Path) -> list[str]:
    prompts = []
    with prompt_file.open("r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            # Strip leading numeric index like "123. prompt text"
            line = re.sub(r"^\s*\d+\.\s*", "", line)
            if line:
                prompts.append(line)
    return prompts


def auto_generate_prompts(target_count: int, seed: int) -> list[str]:
    """Generate diverse prompts automatically."""
    if target_count <= 0:
        return []
    rng = random.Random(seed)

    subjects = [
        "a young woman portrait", "an elderly man portrait", "a child playing in a park",
        "a golden retriever", "a cat on a sofa", "a horse running in a field",
        "a mountain landscape", "a beach at sunset", "a futuristic city skyline",
        "a cozy living room", "a modern office workspace", "a sports car on a wet street",
        "a fantasy castle on a mountain", "a humanoid robot", "an anime character portrait",
        "a still life with fruits", "a product photo of a watch", "a market street scene",
        "a sci-fi spaceship", "a forest with fog",
    ]
    styles = [
        "photorealistic", "cinematic", "ultra detailed", "documentary photography style",
        "editorial photography", "oil painting style", "watercolor style", "anime illustration style",
    ]
    lightings = [
        "golden hour lighting", "soft natural light", "dramatic lighting", "studio lighting",
        "rim lighting", "volumetric lighting", "overcast daylight", "neon lighting",
    ]
    lenses = [
        "35mm lens", "50mm lens", "85mm lens", "wide angle",
        "shallow depth of field", "sharp focus",
    ]
    quality_tags = [
        "high detail", "4k", "clean composition", "realistic texture", "high dynamic range",
    ]

    prompts = []
    for _ in range(target_count):
        s = rng.choice(subjects)
        st = rng.choice(styles)
        l = rng.choice(lightings)
        le = rng.choice(lenses)
        q1, q2 = rng.sample(quality_tags, 2)
        prompts.append(f"{s}, {st}, {l}, {le}, {q1}, {q2}")
    return prompts


def maybe_dedup(prompts: list[str], deduplicate: bool) -> list[str]:
    if not deduplicate:
        return prompts
    seen = set()
    out = []
    for p in prompts:
        if p in seen:
            continue
        seen.add(p)
        out.append(p)
    return out


def expand_prompts_to_target(prompts: list[str], target_count: int) -> list[str]:
    """Expand prompts deterministically to reach target_count."""
    if target_count <= 0 or len(prompts) >= target_count:
        return prompts[:target_count] if target_count > 0 else prompts

    styles = [
        "photorealistic",
        "cinematic",
        "editorial photography",
        "ultra detailed",
        "documentary style",
        "high dynamic range",
    ]
    lights = [
        "golden hour lighting",
        "soft natural light",
        "dramatic lighting",
        "overcast daylight",
        "rim lighting",
        "studio lighting",
    ]
    lenses = [
        "35mm lens",
        "50mm lens",
        "85mm lens",
        "wide angle",
        "shallow depth of field",
        "sharp focus",
    ]

    base_prompts = list(prompts)
    expanded = list(prompts)
    idx = 0
    while len(expanded) < target_count:
        base = base_prompts[idx % len(base_prompts)]
        style = styles[(idx // len(base_prompts)) % len(styles)]
        light = lights[(idx // (len(base_prompts) * len(styles))) % len(lights)]
        lens = lenses[(idx // (len(base_prompts) * len(styles) * len(lights))) % len(lenses)]
        candidate = f"{base}, {style}, {light}, {lens}"
        expanded.append(candidate)
        idx += 1
    return expanded[:target_count]


def save_metadata(rows: list[dict], out_dir: Path) -> None:
    csv_path = out_dir / "metadata.csv"
    jsonl_path = out_dir / "metadata.jsonl"

    fieldnames = ["id", "prompt", "image_relpath", "seed", "width", "height"]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    with jsonl_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_existing_rows(out_dir: Path) -> list[dict]:
    csv_path = out_dir / "metadata.csv"
    if not csv_path.exists():
        return []
    rows = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(
                {
                    "id": int(row["id"]),
                    "prompt": row["prompt"],
                    "image_relpath": row["image_relpath"],
                    "seed": int(row["seed"]),
                    "width": int(row["width"]),
                    "height": int(row["height"]),
                }
            )
    return rows


def write_rank_rows(rows: list[dict], out_dir: Path, rank: int) -> Path:
    rank_path = out_dir / f"metadata.rank{rank}.jsonl"
    with rank_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return rank_path


def merge_rank_rows(out_dir: Path, world_size: int) -> list[dict]:
    merged = []
    for rank in range(world_size):
        path = out_dir / f"metadata.rank{rank}.jsonl"
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                merged.append(json.loads(line))
        path.unlink()
    return merged


def main(args):
    rank, world_size, local_rank = get_dist_info()
    out_dir = Path(args.out_dir)
    image_dir = out_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    existing_rows = load_existing_rows(out_dir) if args.extend_existing else []
    existing_count = len(existing_rows)

    if args.auto_generate_prompts:
        initial_count = args.target_count if args.target_count > 0 else max(args.max_prompts, 0)
        if initial_count <= 0:
            raise ValueError("When --auto-generate-prompts is used, set --target-count or --max-prompts > 0.")
        prompts = auto_generate_prompts(initial_count, args.seed)
    else:
        if not args.prompt_file:
            raise ValueError("--prompt-file is required unless --auto-generate-prompts is set.")
        prompt_file = Path(args.prompt_file)
        prompts = parse_prompts(prompt_file)

    prompts = maybe_dedup(prompts, args.deduplicate)
    desired_total = args.target_count if args.target_count > 0 else len(prompts)
    if args.max_prompts > 0:
        desired_total = min(desired_total, args.max_prompts)
    prompts = expand_prompts_to_target(prompts, desired_total)
    prompts = prompts[:desired_total]

    if args.extend_existing and existing_count >= desired_total:
        if rank == 0:
            print(f"Existing dataset already has {existing_count} samples (>= {desired_total}); nothing to add.")
        return

    start_id = existing_count if args.extend_existing else 0
    prompts_to_generate = prompts[start_id:desired_total]
    total_new = len(prompts_to_generate)

    if desired_total <= 0 or not prompts:
        raise ValueError("No valid prompts found.")

    if total_new == 0:
        if rank == 0:
            print("No new samples to generate.")
        return

    my_indices = [i for i in range(total_new) if i % world_size == rank]
    if not my_indices:
        if rank == 0:
            print("No indices assigned; check world size and target count.")
        return

    device = args.device
    if args.device == "cuda" and world_size > 1:
        device = f"cuda:{local_rank}"

    pipe = StableDiffusion3Pipeline.from_pretrained(
        args.model_id,
        torch_dtype=torch.bfloat16 if args.dtype == "bf16" else torch.float16,
    )
    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=not args.show_progress)

    rows = []
    for local_pos, i in enumerate(my_indices):
        global_id = start_id + i
        prompt = prompts[global_id]
        seed = args.seed + global_id
        generator = torch.Generator(device=device).manual_seed(seed)
        image = pipe(
            prompt=prompt,
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
            height=args.height,
            width=args.width,
            generator=generator,
        ).images[0]

        image_name = f"{global_id:06d}.png"
        image_relpath = f"images/{image_name}"
        image.save(image_dir / image_name)

        rows.append(
            {
                "id": global_id,
                "prompt": prompt,
                "image_relpath": image_relpath,
                "seed": seed,
                "width": args.width,
                "height": args.height,
            }
        )

        if (local_pos + 1) % args.log_every == 0:
            print(f"[rank {rank}] [{local_pos + 1}/{len(my_indices)}] generated")

    rank_file = write_rank_rows(rows, out_dir, rank)

    if world_size > 1:
        import torch.distributed as dist
        dist.init_process_group(backend="nccl")
        dist.barrier()

    if rank == 0:
        new_rows = merge_rank_rows(out_dir, world_size)
        all_rows = existing_rows + new_rows if args.extend_existing else new_rows
        all_rows.sort(key=lambda x: x["id"])
        save_metadata(all_rows, out_dir)
        print(f"Done. Generated {len(new_rows)} new images in: {out_dir}")
        print(f"Total dataset size: {len(all_rows)}")
        print(f"Metadata: {out_dir / 'metadata.csv'} and {out_dir / 'metadata.jsonl'}")

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate an image dataset from prompts.txt")
    parser.add_argument("--prompt-file", type=str, default="data/prompts.txt")
    parser.add_argument("--auto-generate-prompts", action="store_true", help="Automatically generate prompts instead of reading prompt-file.")
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--model-id", type=str, default="stabilityai/stable-diffusion-3-medium-diffusers")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16"])
    parser.add_argument("--num-inference-steps", type=int, default=28)
    parser.add_argument("--guidance-scale", type=float, default=7.0)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--deduplicate", action="store_true")
    parser.add_argument("--target-count", type=int, default=0, help="If >0, auto-expand prompts to this count before generation.")
    parser.add_argument("--max-prompts", type=int, default=0, help="0 means use all prompts")
    parser.add_argument("--extend-existing", action="store_true", help="Append to existing dataset in out-dir up to target-count.")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--show-progress", action="store_true")
    main(parser.parse_args())
