from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import torch

from .config import NCAConfig
from .model import ImageNCA, pick_device, seed_state_from_noise
from .viz import save_gif, save_panel_grid


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate images from a trained NCA checkpoint.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--image-size", type=int, default=None)
    p.add_argument("--steps", type=int, default=256)
    p.add_argument("--frames", type=int, default=24)
    p.add_argument("--hidden-init", choices=["noise", "zeros"], default=None)
    p.add_argument("--hidden-noise-std", type=float, default=None)
    p.add_argument("--dedicated-readout-init", choices=["image", "noise", "zeros"], default=None)
    p.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    return p.parse_args(argv)


@torch.no_grad()
def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    checkpoint_path = Path(args.checkpoint)
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    cfg = NCAConfig(**ckpt["model_config"])
    cfg.validate()
    train_args = ckpt.get("train_args", {})

    image_size = args.image_size or int(train_args.get("image_size", 64))
    hidden_init = args.hidden_init or train_args.get("hidden_init", "noise")
    hidden_noise_std = args.hidden_noise_std
    if hidden_noise_std is None:
        hidden_noise_std = float(train_args.get("hidden_noise_std", 0.05))
    dedicated_readout_init = args.dedicated_readout_init or train_args.get(
        "dedicated_readout_init", "image"
    )

    device = pick_device(args.device)
    model = ImageNCA(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    out_dir = Path(args.out_dir) if args.out_dir else checkpoint_path.parent.parent / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    state = seed_state_from_noise(
        args.batch_size,
        image_size,
        image_size,
        cfg,
        device=device,
        hidden_init=hidden_init,
        hidden_noise_std=hidden_noise_std,
        dedicated_readout_init=dedicated_readout_init,
    )
    capture = sorted(set(torch.linspace(0, args.steps, args.frames).round().int().tolist()))
    frames = []
    generated = model.readout(state)
    if 0 in capture:
        frames.append(generated.detach().cpu())
    for step in range(1, args.steps + 1):
        state = model.step(state)
        if step in capture:
            generated = model.readout(state)
            frames.append(generated.detach().cpu())

    save_panel_grid([("generated", generated.detach().cpu())], out_dir / "generated.png")
    save_gif(frames, out_dir / "generation.gif")
    torch.save({"config": asdict(cfg), "frames": len(frames)}, out_dir / "eval_meta.pt")
    print(f"saved generated samples to {out_dir}")


if __name__ == "__main__":
    main()
