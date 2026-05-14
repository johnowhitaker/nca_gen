from __future__ import annotations

import argparse
import base64
import io
import random
import sys
import threading
from pathlib import Path
from typing import Any

import torch
from flask import Flask, jsonify, render_template, request
from PIL import Image
from torchvision.datasets import FakeData

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from nca_gen.config import NCAConfig
from nca_gen.data import HuggingFaceImageDataset, ImageOnlyDataset, image_transform
from nca_gen.model import ImageNCA, fill_state, pick_device


def tensor_to_data_url(image: torch.Tensor) -> str:
    image = image.detach().float().cpu().clamp(0.0, 1.0)
    if image.ndim == 4:
        image = image[0]
    array = (image.permute(1, 2, 0).numpy() * 255.0).round().astype("uint8")
    pil = Image.fromarray(array, mode="RGB")
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


class ViewerState:
    def __init__(
        self,
        *,
        checkpoint: str,
        dataset: str,
        split: str,
        cache_dir: str | None,
        device_name: str,
        image_size: int | None,
    ):
        self.lock = threading.RLock()
        self.dataset_name = dataset
        self.split = split
        self.cache_dir = cache_dir
        self.device = pick_device(device_name)
        self.image_size_override = image_size

        self.checkpoint_path: Path | None = None
        self.model: ImageNCA | None = None
        self.cfg: NCAConfig | None = None
        self.train_args: dict[str, Any] = {}
        self.image_size = image_size or 64
        self.dataset = None

        self.clean: torch.Tensor | None = None
        self.seed: torch.Tensor | None = None
        self.state: torch.Tensor | None = None
        self.step_count = 0

        if checkpoint:
            self.load_checkpoint(checkpoint)
        else:
            self._load_dataset()

    def load_checkpoint(self, checkpoint: str) -> None:
        path = Path(checkpoint).expanduser()
        if not path.is_absolute():
            path = (ROOT / path).resolve()
        if not path.exists():
            raise FileNotFoundError(f"checkpoint not found: {path}")

        ckpt = torch.load(path, map_location="cpu")
        cfg = NCAConfig(**ckpt["model_config"])
        cfg.validate()
        model = ImageNCA(cfg).to(self.device)
        model.load_state_dict(ckpt["model"])
        model.eval()

        with self.lock:
            self.checkpoint_path = path
            self.cfg = cfg
            self.model = model
            self.train_args = ckpt.get("train_args", {})
            self.image_size = self.image_size_override or int(self.train_args.get("image_size", 64))
            self._load_dataset()
            self.clean = None
            self.seed = None
            self.state = None
            self.step_count = 0

    def _load_dataset(self) -> None:
        if self.dataset_name == "fake":
            self.dataset = ImageOnlyDataset(
                FakeData(
                    size=512,
                    image_size=(3, self.image_size, self.image_size),
                    num_classes=102,
                    transform=image_transform(self.image_size, augment=False),
                )
            )
            return

        self.dataset = HuggingFaceImageDataset(
            self.dataset_name,
            self.split,
            self.image_size,
            self.cache_dir,
            limit=None,
            augment=False,
        )

    def random_image(self) -> dict[str, Any]:
        with self.lock:
            if self.dataset is None:
                self._load_dataset()
            index = random.randrange(len(self.dataset))
            clean = self.dataset[index].unsqueeze(0).float()
            self.clean = clean
            self.seed = clean.clone()
            self._reset_state_locked()
            return self.payload(index=index)

    def apply_noise(self, alpha: float) -> dict[str, Any]:
        with self.lock:
            self._require_clean()
            alpha = max(0.0, min(1.0, float(alpha)))
            noise = torch.rand_like(self.clean)
            self.seed = alpha * self.clean + (1.0 - alpha) * noise
            self._reset_state_locked()
            return self.payload()

    def erase(self, x: int, y: int, size: int) -> dict[str, Any]:
        with self.lock:
            self._require_clean()
            assert self.seed is not None
            size = max(1, int(size))
            _, _, height, width = self.seed.shape
            half = size // 2
            left = max(0, min(width - 1, int(x) - half))
            top = max(0, min(height - 1, int(y) - half))
            right = min(width, left + size)
            bottom = min(height, top + size)
            left = max(0, right - size)
            top = max(0, bottom - size)
            self.seed[:, :, top:bottom, left:right] = torch.rand_like(
                self.seed[:, :, top:bottom, left:right]
            )
            self._reset_state_locked()
            return self.payload()

    @torch.no_grad()
    def run_steps(self, steps: int) -> dict[str, Any]:
        with self.lock:
            self._require_state()
            assert self.model is not None
            steps = max(1, min(512, int(steps)))
            state = self.state.to(self.device)
            for _ in range(steps):
                state = self.model.step(state)
            self.state = state.detach().cpu()
            self.step_count += steps
            return self.payload()

    def reset(self) -> dict[str, Any]:
        with self.lock:
            self._reset_state_locked()
            return self.payload()

    def _reset_state_locked(self) -> None:
        if self.seed is None:
            return
        if self.cfg is None:
            raise RuntimeError("load a checkpoint before initializing state")
        self.state = fill_state(
            self.seed,
            self.cfg,
            hidden_init=self.train_args.get("hidden_init", "noise"),
            hidden_noise_std=float(self.train_args.get("hidden_noise_std", 0.05)),
            dedicated_readout_init=self.train_args.get("dedicated_readout_init", "image"),
        )
        self.step_count = 0

    def _require_clean(self) -> None:
        if self.clean is None:
            raise RuntimeError("load a random image first")
        if self.model is None or self.cfg is None:
            raise RuntimeError("load a checkpoint first")

    def _require_state(self) -> None:
        self._require_clean()
        if self.state is None:
            self._reset_state_locked()

    @torch.no_grad()
    def output_image(self) -> torch.Tensor | None:
        if self.state is None or self.model is None:
            return None
        state = self.state.to(self.device)
        return self.model.readout(state).detach().cpu()

    def payload(self, **extra: Any) -> dict[str, Any]:
        output = self.output_image()
        payload: dict[str, Any] = {
            "checkpoint": str(self.checkpoint_path) if self.checkpoint_path else None,
            "dataset": self.dataset_name,
            "split": self.split,
            "device": str(self.device),
            "image_size": self.image_size,
            "step": self.step_count,
            "model": self.model_info(),
            "clean": tensor_to_data_url(self.clean) if self.clean is not None else None,
            "seed": tensor_to_data_url(self.seed) if self.seed is not None else None,
            "output": tensor_to_data_url(output) if output is not None else None,
        }
        payload.update(extra)
        return payload

    def channel_payload(self, index: int) -> dict[str, Any]:
        with self.lock:
            self._require_state()
            assert self.state is not None and self.cfg is not None
            index = max(0, min(self.cfg.state_channels - 1, int(index)))
            channel = self.state[0, index].detach().float().cpu()
            min_value = float(channel.min())
            max_value = float(channel.max())
            denom = max(max_value - min_value, 1e-8)
            normalized = ((channel - min_value) / denom).unsqueeze(0).repeat(3, 1, 1)
            return {
                "index": index,
                "min": min_value,
                "max": max_value,
                "image": tensor_to_data_url(normalized),
            }

    def model_info(self) -> dict[str, Any] | None:
        if self.cfg is None:
            return None
        return {
            "state_channels": self.cfg.state_channels,
            "hidden_channels": self.cfg.hidden_channels,
            "nca_depth": self.cfg.nca_depth,
            "readout_mode": self.cfg.readout_mode,
            "use_coords": self.cfg.use_coords,
            "output_activation": self.cfg.output_activation,
        }


def json_error(exc: Exception, status: int = 400):
    return jsonify({"error": str(exc)}), status


def create_app(state: ViewerState) -> Flask:
    app = Flask(__name__)

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/status")
    def status():
        with state.lock:
            return jsonify(state.payload())

    @app.post("/api/checkpoint")
    def checkpoint():
        data = request.get_json(force=True)
        try:
            state.load_checkpoint(data.get("path", ""))
            return jsonify(state.payload())
        except Exception as exc:
            return json_error(exc)

    @app.post("/api/random_image")
    def random_image():
        try:
            return jsonify(state.random_image())
        except Exception as exc:
            return json_error(exc)

    @app.post("/api/noise")
    def noise():
        data = request.get_json(force=True)
        try:
            return jsonify(state.apply_noise(float(data.get("alpha", 0.5))))
        except Exception as exc:
            return json_error(exc)

    @app.post("/api/erase")
    def erase():
        data = request.get_json(force=True)
        try:
            return jsonify(
                state.erase(
                    x=int(data.get("x", 0)),
                    y=int(data.get("y", 0)),
                    size=int(data.get("size", 10)),
                )
            )
        except Exception as exc:
            return json_error(exc)

    @app.post("/api/step")
    def step():
        data = request.get_json(force=True)
        try:
            return jsonify(state.run_steps(int(data.get("steps", 1))))
        except Exception as exc:
            return json_error(exc)

    @app.post("/api/reset")
    def reset():
        try:
            return jsonify(state.reset())
        except Exception as exc:
            return json_error(exc)

    @app.get("/api/channel/<int:index>")
    def channel(index: int):
        try:
            return jsonify(state.channel_payload(index))
        except Exception as exc:
            return json_error(exc)

    return app


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Interactive NCA checkpoint viewer.")
    p.add_argument("--checkpoint", default="runs/flowers-inpaint-poc-003/checkpoints/latest.pt")
    p.add_argument("--dataset", default="nkirschi/oxford-flowers")
    p.add_argument("--split", default="test")
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--image-size", type=int, default=None)
    p.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5050)
    p.add_argument("--debug", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    state = ViewerState(
        checkpoint=args.checkpoint,
        dataset=args.dataset,
        split=args.split,
        cache_dir=args.cache_dir,
        device_name=args.device,
        image_size=args.image_size,
    )
    app = create_app(state)
    app.run(host=args.host, port=args.port, debug=args.debug, threaded=True)


if __name__ == "__main__":
    main()
