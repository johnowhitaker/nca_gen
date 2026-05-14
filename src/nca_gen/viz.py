from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import imageio.v2 as imageio
import torch
from PIL import Image, ImageDraw


def _tensor_to_pil(image: torch.Tensor, scale: int = 3) -> Image.Image:
    image = image.detach().float().cpu().clamp(0.0, 1.0)
    if image.ndim != 3 or image.shape[0] != 3:
        raise ValueError("expected image tensor shaped [3, H, W]")
    array = (image.permute(1, 2, 0).numpy() * 255.0).round().astype("uint8")
    pil = Image.fromarray(array, mode="RGB")
    if scale != 1:
        pil = pil.resize((pil.width * scale, pil.height * scale), Image.Resampling.NEAREST)
    return pil


def save_panel_grid(
    columns: Sequence[tuple[str, torch.Tensor]],
    path: str | Path,
    *,
    max_items: int = 8,
    scale: int = 3,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not columns:
        raise ValueError("need at least one column")

    n = min(max_items, *(tensor.shape[0] for _, tensor in columns))
    _, _, height, width = columns[0][1].shape
    thumb_w = width * scale
    thumb_h = height * scale
    label_h = 22
    pad = 8
    canvas_w = pad + len(columns) * (thumb_w + pad)
    canvas_h = pad + label_h + n * (thumb_h + pad)
    canvas = Image.new("RGB", (canvas_w, canvas_h), "white")
    draw = ImageDraw.Draw(canvas)

    for col_idx, (label, tensor) in enumerate(columns):
        x = pad + col_idx * (thumb_w + pad)
        draw.text((x, pad), label, fill=(20, 20, 20))
        for row in range(n):
            y = pad + label_h + row * (thumb_h + pad)
            canvas.paste(_tensor_to_pil(tensor[row], scale=scale), (x, y))

    canvas.save(path)


def save_gif(
    frames: Sequence[torch.Tensor],
    path: str | Path,
    *,
    max_items: int = 8,
    scale: int = 3,
    fps: int = 10,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pil_frames = []
    for frame in frames:
        n = min(max_items, frame.shape[0])
        images = [_tensor_to_pil(frame[i], scale=scale) for i in range(n)]
        pad = 6
        canvas_w = pad + n * (images[0].width + pad)
        canvas_h = pad * 2 + images[0].height
        canvas = Image.new("RGB", (canvas_w, canvas_h), "white")
        for i, img in enumerate(images):
            canvas.paste(img, (pad + i * (img.width + pad), pad))
        pil_frames.append(canvas)
    imageio.mimsave(path, pil_frames, duration=1.0 / fps)


def save_metrics_plot(metrics_path: str | Path, out_path: str | Path) -> None:
    metrics_path = Path(metrics_path)
    out_path = Path(out_path)
    if not metrics_path.exists():
        return

    rows = []
    with metrics_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        return

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = [row["step"] for row in rows]
    fig, ax = plt.subplots(1, 1, figsize=(7, 4), dpi=140)
    for key in ["loss", "mse", "val_mse", "val_erase_mse", "val_context_mse", "range_penalty"]:
        if any(key in row for row in rows):
            xs = [row["step"] for row in rows if key in row]
            ys = [row[key] for row in rows if key in row]
            ax.plot(xs, ys, label=key)
    ax.set_xlabel("step")
    ax.set_ylabel("value")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
