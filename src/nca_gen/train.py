from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from tqdm.auto import tqdm

from .config import NCAConfig
from .data import DataSpec, infinite_batches, make_dataloader
from .model import (
    ImageNCA,
    add_square_noise_erase,
    amp_context,
    fill_state,
    pick_device,
    seed_state_from_image,
    seed_state_from_noise,
)
from .viz import save_gif, save_metrics_plot, save_panel_grid


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train an NCA image generator/denoiser.")
    p.add_argument("--dataset", default="nkirschi/oxford-flowers")
    p.add_argument("--split", default="train")
    p.add_argument("--hf-cache-dir", default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--image-size", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=4)

    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--unroll-min", type=int, default=32)
    p.add_argument("--unroll-max", type=int, default=96)
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)

    p.add_argument("--state-channels", type=int, default=16)
    p.add_argument("--nca-hidden", type=int, default=96)
    p.add_argument(
        "--nca-depth",
        type=int,
        default=2,
        help="Number of learnable 1x1 update-network layers. 2 preserves the original model.",
    )
    p.add_argument("--update-rate", type=float, default=0.5)
    p.add_argument("--delta-scale", type=float, default=0.1)
    p.add_argument("--use-coords", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--readout-mode", choices=["rgb", "dedicated"], default="rgb")
    p.add_argument("--output-activation", choices=["identity", "sigmoid"], default="identity")
    p.add_argument("--padding-mode", choices=["circular", "reflect", "replicate"], default="reflect")

    p.add_argument("--alpha-min", type=float, default=0.0)
    p.add_argument("--alpha-max", type=float, default=0.75)
    p.add_argument("--erase-prob", type=float, default=0.0)
    p.add_argument("--erase-size", type=int, default=10)
    p.add_argument("--hidden-init", choices=["noise", "zeros"], default="noise")
    p.add_argument("--hidden-noise-std", type=float, default=0.05)
    p.add_argument(
        "--dedicated-readout-init",
        choices=["image", "noise", "zeros"],
        default="image",
        help="Only used with --readout-mode dedicated.",
    )
    p.add_argument("--range-loss-weight", type=float, default=0.05)
    p.add_argument("--state-loss-weight", type=float, default=1e-5)

    p.add_argument("--run-root", default="runs")
    p.add_argument("--run-name", default=None)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--sample-every", type=int, default=50)
    p.add_argument("--checkpoint-every", type=int, default=100)
    p.add_argument("--sample-items", type=int, default=8)
    p.add_argument("--sample-recon-steps", type=int, default=None)
    p.add_argument("--gif-steps", type=int, default=128)
    p.add_argument("--gif-frames", type=int, default=16)
    p.add_argument("--gif-fps", type=int, default=10)

    p.add_argument("--val-items", type=int, default=128)
    p.add_argument("--val-split", default="test")
    p.add_argument("--val-every", type=int, default=50)
    p.add_argument("--val-unroll", type=int, default=None)
    p.add_argument("--val-chunk-size", type=int, default=64)
    p.add_argument("--val-alpha-min", type=float, default=0.0)
    p.add_argument("--val-alpha-max", type=float, default=1.0)
    p.add_argument("--val-alpha-bins", type=int, default=8)
    p.add_argument(
        "--val-erase-prob",
        type=float,
        default=None,
        help="Defaults to --erase-prob. Set separately for inpainting-focused validation.",
    )
    p.add_argument("--val-seed", type=int, default=1007)

    p.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    p.add_argument("--seed", type=int, default=7)
    return p.parse_args(argv)


def make_run_dir(args: argparse.Namespace) -> Path:
    root = Path(args.run_root)
    if args.run_name:
        name = args.run_name
    else:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        name = f"flowers-nca-{stamp}"
    run_dir = root / name
    (run_dir / "samples").mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    return run_dir


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)


def append_jsonl(path: Path, obj: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, sort_keys=True) + "\n")


def save_checkpoint(
    path: Path,
    model: nn.Module,
    cfg: NCAConfig,
    args: argparse.Namespace,
    step: int,
    optimizer: torch.optim.Optimizer,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "step": step,
            "model": model.state_dict(),
            "model_config": asdict(cfg),
            "train_args": vars(args),
            "optimizer": optimizer.state_dict(),
        },
        path,
    )


@dataclass
class FixedValidationBatch:
    clean: torch.Tensor
    noised: torch.Tensor
    state0: torch.Tensor
    alpha: torch.Tensor
    erase_mask: torch.Tensor


def collect_image_batch(loader, count: int) -> torch.Tensor:
    chunks: list[torch.Tensor] = []
    seen = 0
    for batch in loader:
        chunks.append(batch)
        seen += batch.shape[0]
        if seen >= count:
            break
    if not chunks:
        raise RuntimeError("validation loader produced no images")
    return torch.cat(chunks, dim=0)[:count].clone()


def make_fixed_validation_batch(args: argparse.Namespace, cfg: NCAConfig) -> FixedValidationBatch | None:
    if args.val_items <= 0:
        return None
    if not 0.0 <= args.val_alpha_min <= args.val_alpha_max <= 1.0:
        raise ValueError("validation alpha range must satisfy 0 <= min <= max <= 1")
    if args.val_every <= 0:
        raise ValueError("val_every must be positive when val_items > 0")
    val_erase_prob = args.erase_prob if args.val_erase_prob is None else args.val_erase_prob
    if not 0.0 <= val_erase_prob <= 1.0:
        raise ValueError("val_erase_prob must be in [0, 1]")

    val_data = DataSpec(
        dataset=args.dataset,
        split=args.val_split,
        image_size=args.image_size,
        batch_size=min(args.val_items, max(1, args.val_chunk_size)),
        num_workers=args.num_workers,
        cache_dir=args.hf_cache_dir,
        limit=None,
        augment=False,
        shuffle=False,
        drop_last=False,
    )
    val_loader = make_dataloader(val_data)
    clean = collect_image_batch(val_loader, args.val_items)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(args.val_seed)
    noise = torch.rand(clean.shape, generator=gen, dtype=clean.dtype)
    alpha = torch.linspace(
        args.val_alpha_min,
        args.val_alpha_max,
        clean.shape[0],
        dtype=clean.dtype,
    ).view(-1, 1, 1, 1)
    noised = alpha * clean + (1.0 - alpha) * noise
    noised, erase_mask = add_square_noise_erase(
        noised,
        erase_prob=val_erase_prob,
        erase_size=args.erase_size,
        generator=gen,
    )

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(args.val_seed + 1)
        state0 = fill_state(
            noised,
            cfg,
            hidden_init=args.hidden_init,
            hidden_noise_std=args.hidden_noise_std,
            dedicated_readout_init=args.dedicated_readout_init,
        )

    return FixedValidationBatch(
        clean=clean,
        noised=noised,
        state0=state0,
        alpha=alpha,
        erase_mask=erase_mask,
    )


@torch.no_grad()
def evaluate_fixed_validation(
    model: ImageNCA,
    val: FixedValidationBatch,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, float | int]:
    model.eval()
    unroll = args.val_unroll or args.unroll_max
    chunk_size = min(args.val_chunk_size, val.clean.shape[0])
    mse_chunks: list[torch.Tensor] = []
    erase_sse = 0.0
    erase_count = 0
    context_sse = 0.0
    context_count = 0

    for start in range(0, val.clean.shape[0], chunk_size):
        stop = min(start + chunk_size, val.clean.shape[0])
        clean = val.clean[start:stop].to(device, non_blocking=True)
        state = val.state0[start:stop].to(device, non_blocking=True)
        erase_mask = val.erase_mask[start:stop].to(device, non_blocking=True)
        with amp_context(device, args.amp):
            state = model(state, unroll)
            pred = model.readout(state)
            squared_error = (pred - clean).square()
            mse_per_image = squared_error.mean(dim=(1, 2, 3))
        mse_chunks.append(mse_per_image.detach().float().cpu())

        erase_mask_rgb = erase_mask.expand_as(squared_error)
        if erase_mask_rgb.any():
            erase_error = squared_error[erase_mask_rgb].detach().float()
            erase_sse += float(erase_error.sum().cpu())
            erase_count += int(erase_error.numel())
        context_mask_rgb = ~erase_mask_rgb
        if context_mask_rgb.any():
            context_error = squared_error[context_mask_rgb].detach().float()
            context_sse += float(context_error.sum().cpu())
            context_count += int(context_error.numel())

    mse = torch.cat(mse_chunks, dim=0)
    alpha = val.alpha.view(-1)
    metrics: dict[str, float | int] = {
        "val_mse": float(mse.mean()),
        "val_unroll": int(unroll),
        "val_items": int(mse.numel()),
    }
    if erase_count > 0:
        metrics["val_erase_mse"] = erase_sse / erase_count
    if context_count > 0:
        metrics["val_context_mse"] = context_sse / context_count

    if args.val_alpha_bins > 0:
        edges = torch.linspace(args.val_alpha_min, args.val_alpha_max, args.val_alpha_bins + 1)
        for idx in range(args.val_alpha_bins):
            left = edges[idx]
            right = edges[idx + 1]
            if idx == args.val_alpha_bins - 1:
                mask = (alpha >= left) & (alpha <= right)
            else:
                mask = (alpha >= left) & (alpha < right)
            if mask.any():
                metrics[f"val_mse_bin_{idx:02d}"] = float(mse[mask].mean())
                metrics[f"val_alpha_bin_{idx:02d}"] = float(alpha[mask].mean())
    return metrics


@torch.no_grad()
def save_samples(
    model: ImageNCA,
    clean_cpu: torch.Tensor,
    cfg: NCAConfig,
    args: argparse.Namespace,
    run_dir: Path,
    step: int,
    device: torch.device,
) -> None:
    model.eval()
    clean = clean_cpu[: args.sample_items].to(device)
    recon_steps = args.sample_recon_steps or args.unroll_max
    state, noised, _ = seed_state_from_image(
        clean,
        cfg,
        alpha_min=args.alpha_min,
        alpha_max=args.alpha_max,
        hidden_init=args.hidden_init,
        hidden_noise_std=args.hidden_noise_std,
        dedicated_readout_init=args.dedicated_readout_init,
        erase_prob=args.erase_prob,
        erase_size=args.erase_size,
    )
    state = model(state, recon_steps)
    recon = model.readout(state)

    gen_state = seed_state_from_noise(
        clean.shape[0],
        clean.shape[2],
        clean.shape[3],
        cfg,
        device=device,
        dtype=clean.dtype,
        hidden_init=args.hidden_init,
        hidden_noise_std=args.hidden_noise_std,
        dedicated_readout_init=args.dedicated_readout_init,
    )
    capture = sorted(set(torch.linspace(0, args.gif_steps, args.gif_frames).round().int().tolist()))
    frames: list[torch.Tensor] = []
    generated = model.readout(gen_state)
    if 0 in capture:
        frames.append(generated.detach().cpu())
    for t in range(1, args.gif_steps + 1):
        gen_state = model.step(gen_state)
        if t in capture:
            generated = model.readout(gen_state)
            frames.append(generated.detach().cpu())

    clean_cpu = clean.detach().cpu()
    noised_cpu = noised.detach().cpu()
    recon_cpu = recon.detach().cpu()
    generated_cpu = generated.detach().cpu()
    sample_dir = run_dir / "samples"
    save_panel_grid(
        [
            ("clean", clean_cpu),
            ("noised", noised_cpu),
            ("recon", recon_cpu),
            ("generated", generated_cpu),
        ],
        sample_dir / f"comparison_{step:06d}.png",
        max_items=args.sample_items,
    )
    save_panel_grid(
        [("generated", generated_cpu)],
        sample_dir / f"generated_{step:06d}.png",
        max_items=args.sample_items,
    )
    save_gif(
        frames,
        sample_dir / f"generation_{step:06d}.gif",
        max_items=args.sample_items,
        fps=args.gif_fps,
    )


@torch.no_grad()
def save_validation_samples(
    model: ImageNCA,
    val: FixedValidationBatch,
    args: argparse.Namespace,
    run_dir: Path,
    step: int,
    device: torch.device,
) -> None:
    model.eval()
    item_count = min(args.sample_items, val.clean.shape[0])
    sample_idx = torch.linspace(0, val.clean.shape[0] - 1, item_count).round().long()
    clean = val.clean[sample_idx].to(device)
    noised = val.noised[sample_idx].to(device)
    state = val.state0[sample_idx].to(device)
    state = model(state, args.val_unroll or args.unroll_max)
    recon = model.readout(state)
    save_panel_grid(
        [
            ("val clean", clean.detach().cpu()),
            ("fixed noised", noised.detach().cpu()),
            ("val recon", recon.detach().cpu()),
        ],
        run_dir / "samples" / f"validation_{step:06d}.png",
        max_items=args.sample_items,
    )


def append_run_journal(run_dir: Path, args: argparse.Namespace, step: int | None = None) -> None:
    journal = run_dir / "journal.md"
    if not journal.exists():
        with journal.open("w", encoding="utf-8") as f:
            f.write(f"# Run Journal: {run_dir.name}\n\n")
            f.write("## Setup\n\n")
            f.write(f"- Dataset: `{args.dataset}` split `{args.split}`\n")
            f.write(f"- Image size: `{args.image_size}`\n")
            f.write(f"- State channels: `{args.state_channels}`\n")
            f.write(f"- NCA update depth: `{args.nca_depth}`\n")
            f.write(f"- Readout mode: `{args.readout_mode}`\n")
            f.write(f"- Coordinates: `{args.use_coords}`\n")
            f.write(f"- Alpha range: `{args.alpha_min}` to `{args.alpha_max}`\n")
            f.write(f"- Square erase: prob `{args.erase_prob}`, size `{args.erase_size}` px\n")
            f.write(f"- Unroll range: `{args.unroll_min}` to `{args.unroll_max}`\n")
            if args.val_items > 0:
                val_erase_prob = args.erase_prob if args.val_erase_prob is None else args.val_erase_prob
                f.write(
                    f"- Fixed validation: `{args.val_items}` samples from `{args.val_split}`, "
                    f"alpha `{args.val_alpha_min}` to `{args.val_alpha_max}`, "
                    f"erase prob `{val_erase_prob}`\n"
                )
            f.write("\n")
    if step is not None:
        with journal.open("a", encoding="utf-8") as f:
            f.write(f"## Step {step}\n\n")
            f.write(f"- Comparison: [comparison_{step:06d}.png](samples/comparison_{step:06d}.png)\n")
            f.write(f"- Generated grid: [generated_{step:06d}.png](samples/generated_{step:06d}.png)\n")
            f.write(f"- Generation GIF: [generation_{step:06d}.gif](samples/generation_{step:06d}.gif)\n")
            if args.val_items > 0:
                f.write(f"- Fixed validation: [validation_{step:06d}.png](samples/validation_{step:06d}.png)\n")
            f.write("- Metrics plot: [loss.png](samples/loss.png)\n\n")


def train(args: argparse.Namespace) -> Path:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if args.unroll_min <= 0 or args.unroll_max < args.unroll_min:
        raise ValueError("unroll range must satisfy 0 < unroll_min <= unroll_max")

    run_dir = make_run_dir(args)
    cfg = NCAConfig(
        state_channels=args.state_channels,
        hidden_channels=args.nca_hidden,
        nca_depth=args.nca_depth,
        update_rate=args.update_rate,
        delta_scale=args.delta_scale,
        use_coords=args.use_coords,
        readout_mode=args.readout_mode,
        output_activation=args.output_activation,
        padding_mode=args.padding_mode,
    )
    cfg.validate()

    write_json(
        run_dir / "config.json",
        {
            "model": asdict(cfg),
            "train": vars(args),
        },
    )
    append_run_journal(run_dir, args)

    device = pick_device(args.device)
    data = DataSpec(
        dataset=args.dataset,
        split=args.split,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        cache_dir=args.hf_cache_dir,
        limit=args.limit,
        augment=True,
    )
    loader = make_dataloader(data)
    batches = infinite_batches(loader)
    sample_clean = next(batches)[: args.sample_items].clone()
    fixed_val = make_fixed_validation_batch(args, cfg)

    model = ImageNCA(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    metrics_path = run_dir / "metrics.jsonl"

    progress = tqdm(range(1, args.steps + 1), desc=f"training {run_dir.name}")
    for step in progress:
        model.train()
        clean = next(batches).to(device, non_blocking=True)
        state, _noised, alpha = seed_state_from_image(
            clean,
            cfg,
            alpha_min=args.alpha_min,
            alpha_max=args.alpha_max,
            hidden_init=args.hidden_init,
            hidden_noise_std=args.hidden_noise_std,
            dedicated_readout_init=args.dedicated_readout_init,
            erase_prob=args.erase_prob,
            erase_size=args.erase_size,
        )
        unroll = random.randint(args.unroll_min, args.unroll_max)

        with amp_context(device, args.amp):
            state = model(state, unroll)
            raw = model.readout_raw(state)
            pred = model.readout(state)
            mse = F.mse_loss(pred, clean)
            range_penalty = (F.relu(-raw).square() + F.relu(raw - 1.0).square()).mean()
            state_penalty = state.square().mean()
            loss = (
                mse
                + args.range_loss_weight * range_penalty
                + args.state_loss_weight * state_penalty
            )

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        should_log = step == 1 or step % args.log_every == 0 or step == args.steps
        should_validate = (
            fixed_val is not None
            and (step == 1 or step % args.val_every == 0 or step == args.steps)
        )
        if should_log or should_validate:
            metric = {
                "step": step,
                "loss": float(loss.detach().cpu()),
                "mse": float(mse.detach().cpu()),
                "range_penalty": float(range_penalty.detach().cpu()),
                "state_penalty": float(state_penalty.detach().cpu()),
                "alpha_mean": float(alpha.mean().detach().cpu()),
                "unroll": unroll,
                "lr": optimizer.param_groups[0]["lr"],
            }
            if should_validate and fixed_val is not None:
                metric.update(evaluate_fixed_validation(model, fixed_val, args, device))
            append_jsonl(metrics_path, metric)
            postfix = {"loss": f"{metric['loss']:.4f}", "mse": f"{metric['mse']:.4f}"}
            if "val_mse" in metric:
                postfix["val"] = f"{metric['val_mse']:.4f}"
            progress.set_postfix(**postfix)
            print(json.dumps(metric), flush=True)

        if step == 1 or step % args.sample_every == 0 or step == args.steps:
            save_samples(model, sample_clean, cfg, args, run_dir, step, device)
            if fixed_val is not None:
                save_validation_samples(model, fixed_val, args, run_dir, step, device)
            save_metrics_plot(metrics_path, run_dir / "samples" / "loss.png")
            append_run_journal(run_dir, args, step)

        if step == args.steps or step % args.checkpoint_every == 0:
            save_checkpoint(run_dir / "checkpoints" / "latest.pt", model, cfg, args, step, optimizer)
            if step % args.checkpoint_every == 0:
                save_checkpoint(
                    run_dir / "checkpoints" / f"step_{step:06d}.pt",
                    model,
                    cfg,
                    args,
                    step,
                    optimizer,
                )

    return run_dir


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run_dir = train(args)
    print(f"saved run to {run_dir}", flush=True)


if __name__ == "__main__":
    main()
