from __future__ import annotations

from contextlib import nullcontext
from typing import Iterator

import torch
from torch import nn
import torch.nn.functional as F

from .config import NCAConfig


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def amp_context(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def coordinate_features(
    batch: int,
    height: int,
    width: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    y = torch.linspace(-1.0, 1.0, height, device=device, dtype=dtype)
    x = torch.linspace(-1.0, 1.0, width, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    rr = torch.sqrt(xx.square() + yy.square()) / 2.0**0.5
    coords = torch.stack([xx, yy, rr], dim=0)
    return coords.unsqueeze(0).expand(batch, -1, -1, -1)


class ImageNCA(nn.Module):
    """A local-update neural cellular automaton for image states."""

    def __init__(self, cfg: NCAConfig):
        super().__init__()
        cfg.validate()
        self.cfg = cfg

        filters = torch.stack(
            [
                torch.tensor(
                    [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]
                ),
                torch.tensor(
                    [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]
                )
                / 8.0,
                torch.tensor(
                    [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]
                )
                / 8.0,
                torch.tensor(
                    [[1.0, 2.0, 1.0], [2.0, -12.0, 2.0], [1.0, 2.0, 1.0]]
                )
                / 16.0,
            ]
        ).float()
        self.register_buffer("filters", filters)

        perceived = cfg.total_perceived_channels * len(filters)
        self.w1 = nn.Conv2d(perceived, cfg.hidden_channels, 1)
        self.hidden_layers = nn.ModuleList(
            nn.Conv2d(cfg.hidden_channels, cfg.hidden_channels, 1)
            for _ in range(cfg.nca_depth - 2)
        )
        self.w2 = nn.Conv2d(cfg.hidden_channels, cfg.state_channels, 1, bias=False)
        nn.init.zeros_(self.w2.weight)

    def perceive(self, state: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = state.shape
        if self.cfg.use_coords:
            coords = coordinate_features(
                batch,
                height,
                width,
                device=state.device,
                dtype=state.dtype,
            )
            x = torch.cat([state, coords], dim=1)
        else:
            x = state

        batch, channels, height, width = x.shape
        y = x.reshape(batch * channels, 1, height, width)
        y = F.pad(y, (1, 1, 1, 1), mode=self.cfg.padding_mode)
        y = F.conv2d(y, self.filters[:, None].to(dtype=y.dtype))
        return y.reshape(batch, channels * self.filters.shape[0], height, width)

    def step(self, state: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.w1(self.perceive(state)))
        for layer in self.hidden_layers:
            x = F.relu(layer(x))
        delta = self.w2(x)
        delta = torch.tanh(delta) * self.cfg.delta_scale
        if self.cfg.update_rate < 1.0:
            mask = torch.rand(
                state.shape[0],
                1,
                state.shape[2],
                state.shape[3],
                device=state.device,
            )
            delta = delta * (mask < self.cfg.update_rate).to(delta.dtype)
        return state + delta

    def forward(self, state: torch.Tensor, steps: int) -> torch.Tensor:
        for _ in range(steps):
            state = self.step(state)
        return state

    def readout_raw(self, state: torch.Tensor) -> torch.Tensor:
        return state[:, self.cfg.readout_start : self.cfg.readout_stop]

    def readout(self, state: torch.Tensor) -> torch.Tensor:
        return activate_output(self.readout_raw(state), self.cfg.output_activation)


def activate_output(x: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "identity":
        return x
    if mode == "sigmoid":
        return torch.sigmoid(x)
    raise ValueError(f"unknown output activation: {mode}")


def hidden_slice(cfg: NCAConfig) -> slice:
    if cfg.readout_mode == "rgb":
        return slice(3, cfg.state_channels)
    return slice(3, cfg.state_channels - 3)


def fill_state(
    image_seed: torch.Tensor,
    cfg: NCAConfig,
    *,
    hidden_init: str,
    hidden_noise_std: float,
    dedicated_readout_init: str,
) -> torch.Tensor:
    cfg.validate()
    batch, _, height, width = image_seed.shape
    state = image_seed.new_zeros(batch, cfg.state_channels, height, width)
    state[:, :3] = image_seed

    hs = hidden_slice(cfg)
    if hs.stop > hs.start and hidden_init == "noise":
        state[:, hs] = hidden_noise_std * torch.randn_like(state[:, hs])
    elif hidden_init != "zeros":
        raise ValueError(f"unknown hidden_init: {hidden_init}")

    if cfg.readout_mode == "dedicated":
        out = state[:, cfg.readout_start : cfg.readout_stop]
        if dedicated_readout_init == "image":
            out.copy_(image_seed)
        elif dedicated_readout_init == "noise":
            out.copy_(torch.rand_like(out))
        elif dedicated_readout_init == "zeros":
            pass
        else:
            raise ValueError(f"unknown dedicated_readout_init: {dedicated_readout_init}")
    return state


def add_square_noise_erase(
    images: torch.Tensor,
    *,
    erase_prob: float,
    erase_size: int,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Replace a random square in a subset of images with fresh uniform noise."""

    if not 0.0 <= erase_prob <= 1.0:
        raise ValueError("erase_prob must be in [0, 1]")
    if erase_prob == 0.0 or erase_size <= 0:
        mask = torch.zeros(
            images.shape[0],
            1,
            images.shape[2],
            images.shape[3],
            device=images.device,
            dtype=torch.bool,
        )
        return images, mask

    batch, channels, height, width = images.shape
    size = min(erase_size, height, width)
    out = images.clone()
    mask = torch.zeros(batch, 1, height, width, device=images.device, dtype=torch.bool)
    selected = torch.rand(batch, device=images.device, generator=generator) < erase_prob

    for idx in selected.nonzero(as_tuple=False).flatten().tolist():
        top = int(torch.randint(0, height - size + 1, (1,), device=images.device, generator=generator))
        left = int(torch.randint(0, width - size + 1, (1,), device=images.device, generator=generator))
        patch = torch.rand(
            channels,
            size,
            size,
            device=images.device,
            dtype=images.dtype,
            generator=generator,
        )
        out[idx, :, top : top + size, left : left + size] = patch
        mask[idx, :, top : top + size, left : left + size] = True
    return out, mask


def seed_state_from_image(
    clean: torch.Tensor,
    cfg: NCAConfig,
    *,
    alpha_min: float,
    alpha_max: float,
    hidden_init: str,
    hidden_noise_std: float,
    dedicated_readout_init: str,
    erase_prob: float = 0.0,
    erase_size: int = 10,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not 0.0 <= alpha_min <= alpha_max <= 1.0:
        raise ValueError("alpha range must satisfy 0 <= alpha_min <= alpha_max <= 1")
    noise = torch.rand_like(clean)
    alpha = torch.empty(clean.shape[0], 1, 1, 1, device=clean.device, dtype=clean.dtype)
    alpha.uniform_(alpha_min, alpha_max)
    noised = alpha * clean + (1.0 - alpha) * noise
    noised, _erase_mask = add_square_noise_erase(
        noised,
        erase_prob=erase_prob,
        erase_size=erase_size,
    )
    state = fill_state(
        noised,
        cfg,
        hidden_init=hidden_init,
        hidden_noise_std=hidden_noise_std,
        dedicated_readout_init=dedicated_readout_init,
    )
    return state, noised, alpha


def seed_state_from_noise(
    batch: int,
    height: int,
    width: int,
    cfg: NCAConfig,
    *,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    hidden_init: str,
    hidden_noise_std: float,
    dedicated_readout_init: str,
) -> torch.Tensor:
    image_seed = torch.rand(batch, 3, height, width, device=device, dtype=dtype)
    return fill_state(
        image_seed,
        cfg,
        hidden_init=hidden_init,
        hidden_noise_std=hidden_noise_std,
        dedicated_readout_init=dedicated_readout_init,
    )


def iterate_generation(
    model: ImageNCA,
    state: torch.Tensor,
    steps: int,
    capture_steps: set[int],
) -> Iterator[tuple[int, torch.Tensor]]:
    if 0 in capture_steps:
        yield 0, model.readout(state)
    for step in range(1, steps + 1):
        state = model.step(state)
        if step in capture_steps:
            yield step, model.readout(state)
