from __future__ import annotations

from typing import Any

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn

from .channel_config import NUM_CHANNELS


class EncoderUNetModel(nn.Module):
    def __init__(
        self,
        n_channels: int = NUM_CHANNELS,
        encoder_name: str = "resnet101",
        encoder_weights: str | None = None,
        decoder_channels: tuple[int, ...] = (256, 128, 64, 32, 16),
        encoder_kwargs: dict[str, Any] | None = None,
        classes: int = 1,
        activation: str | None = None,
    ) -> None:
        super().__init__()
        self.unet = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=n_channels,
            classes=classes,
            activation=activation,
            decoder_channels=decoder_channels,
            **dict(encoder_kwargs or {}),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.unet(x)


def build_model() -> EncoderUNetModel:
    return EncoderUNetModel()
