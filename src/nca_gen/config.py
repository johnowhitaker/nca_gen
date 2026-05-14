from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


ReadoutMode = Literal["rgb", "dedicated"]
OutputActivation = Literal["identity", "sigmoid"]
PaddingMode = Literal["circular", "reflect", "replicate"]


@dataclass
class NCAConfig:
    """Model-facing NCA configuration.

    `state_channels` counts only mutable channels. Coordinate features are fixed
    inputs to perception and are not updated by the NCA.
    """

    state_channels: int = 16
    hidden_channels: int = 96
    nca_depth: int = 2
    update_rate: float = 0.5
    delta_scale: float = 0.1
    use_coords: bool = True
    readout_mode: ReadoutMode = "rgb"
    output_activation: OutputActivation = "identity"
    padding_mode: PaddingMode = "reflect"

    @property
    def coord_channels(self) -> int:
        return 3 if self.use_coords else 0

    @property
    def total_perceived_channels(self) -> int:
        return self.state_channels + self.coord_channels

    @property
    def min_state_channels(self) -> int:
        return 6 if self.readout_mode == "dedicated" else 3

    @property
    def readout_start(self) -> int:
        if self.readout_mode == "rgb":
            return 0
        return self.state_channels - 3

    @property
    def readout_stop(self) -> int:
        return self.readout_start + 3

    def validate(self) -> None:
        if self.state_channels < self.min_state_channels:
            raise ValueError(
                f"state_channels={self.state_channels} is too small for "
                f"readout_mode={self.readout_mode}; need at least {self.min_state_channels}"
            )
        if self.nca_depth < 2:
            raise ValueError("nca_depth must be at least 2")
        if not 0.0 < self.update_rate <= 1.0:
            raise ValueError("update_rate must be in (0, 1]")
        if self.delta_scale <= 0.0:
            raise ValueError("delta_scale must be positive")
        if self.padding_mode not in {"circular", "reflect", "replicate"}:
            raise ValueError(f"unknown padding_mode: {self.padding_mode}")
        if self.output_activation not in {"identity", "sigmoid"}:
            raise ValueError(f"unknown output_activation: {self.output_activation}")
