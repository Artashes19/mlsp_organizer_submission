from __future__ import annotations

import math
import os
from dataclasses import dataclass

import torch

from .channel_config import (
    CHANNEL_ORDER,
    INPUT_DISTANCE_CHANNEL,
    INPUT_REFLECTANCE_CHANNEL,
    INPUT_TRANSMITTANCE_CHANNEL,
    MIN_DISTANCE_M,
    NORMALIZATION_STATS,
    NUM_CHANNELS,
)


@dataclass
class RadarSample:
    file_name: str
    h: int
    w: int
    x_ant: float
    y_ant: float
    azimuth: float
    freq_mhz: float
    input_img: torch.Tensor
    radiation_pattern: torch.Tensor
    mask: torch.Tensor
    floor_plan: torch.Tensor
    sparse_img: torch.Tensor | None = None


def calculate_antenna_gain(
    radiation_pattern: torch.Tensor,
    width: int,
    height: int,
    azimuth: float,
    x_ant: float,
    y_ant: float,
) -> torch.Tensor:
    x_grid = torch.arange(width, dtype=torch.float32).expand(height, width)
    y_grid = torch.arange(height, dtype=torch.float32).view(-1, 1).expand(height, width)
    angles = -(180.0 / torch.pi) * torch.atan2((y_ant - y_grid), (x_ant - x_grid)) + 180.0 + azimuth
    angles = torch.remainder(angles, 360).to(torch.long)
    return radiation_pattern[angles]


def encode_frequency_fourier(freq_mhz: float) -> tuple[float, float, float, float]:
    freq_clamped = max(100.0, min(7000.0, float(freq_mhz)))
    log_min, log_max = math.log(100.0), math.log(7000.0)
    t = (math.log(freq_clamped) - log_min) / (log_max - log_min)
    values: list[float] = []
    for level in range(2):
        scale = 2**level
        values.append(math.sin(2.0 * math.pi * scale * t))
        values.append(math.cos(2.0 * math.pi * scale * t))
    return tuple(values)  # type: ignore[return-value]


def normalize_input(input_tensor: torch.Tensor) -> torch.Tensor:
    normalized = input_tensor.clone()
    stats = NORMALIZATION_STATS
    eps = float(os.environ.get("INDOOR_DIST_EPS", "1e-6"))

    for idx, ch_name in enumerate(CHANNEL_ORDER):
        if ch_name == "reflectance":
            _standardize_nonzero(normalized[idx], stats["r"]["mean_nz"], stats["r"]["std_nz"])
        elif ch_name == "transmittance":
            _standardize_nonzero(normalized[idx], stats["t"]["mean_nz"], stats["t"]["std_nz"])
        elif ch_name == "distance":
            channel = torch.log(normalized[idx].clamp_min(MIN_DISTANCE_M) + eps)
            normalized[idx] = (channel - stats["d"]["log_mean"]) / stats["d"]["log_std"]
        elif ch_name == "sparse":
            _standardize_nonzero(normalized[idx], stats["s"]["mean_nz"], stats["s"]["std_nz"])
        elif ch_name == "antenna_gain":
            _standardize_nonzero(normalized[idx], stats["g"]["mean_nz"], stats["g"]["std_nz"])
    return normalized


def _standardize_nonzero(channel: torch.Tensor, mean: float, std: float) -> None:
    mask = channel != 0
    if mask.any():
        channel[mask] = (channel[mask] - float(mean)) / float(std)


def featurize(sample: RadarSample) -> torch.Tensor:
    reflectance = sample.input_img[INPUT_REFLECTANCE_CHANNEL]
    transmittance = sample.input_img[INPUT_TRANSMITTANCE_CHANNEL]
    distance = sample.input_img[INPUT_DISTANCE_CHANNEL]
    antenna_gain = calculate_antenna_gain(
        sample.radiation_pattern,
        sample.w,
        sample.h,
        sample.azimuth,
        sample.x_ant,
        sample.y_ant,
    )
    freq_values = encode_frequency_fourier(sample.freq_mhz)
    sparse_data = sample.sparse_img
    if sparse_data is not None:
        sample.mask[sparse_data != 0] = 0

    out = torch.zeros((NUM_CHANNELS, sample.h, sample.w), dtype=torch.float32)
    for idx, ch_name in enumerate(CHANNEL_ORDER):
        if ch_name == "reflectance":
            out[idx] = reflectance
        elif ch_name == "transmittance":
            out[idx] = transmittance
        elif ch_name == "distance":
            out[idx] = distance
        elif ch_name == "antenna_gain":
            out[idx] = antenna_gain
        elif ch_name == "freq_sin_1":
            out[idx].fill_(freq_values[0])
        elif ch_name == "freq_cos_1":
            out[idx].fill_(freq_values[1])
        elif ch_name == "freq_sin_2":
            out[idx].fill_(freq_values[2])
        elif ch_name == "freq_cos_2":
            out[idx].fill_(freq_values[3])
        elif ch_name == "mask":
            out[idx] = sample.mask
        elif ch_name == "floor_plan":
            out[idx] = sample.floor_plan
        elif ch_name == "sparse" and sparse_data is not None:
            out[idx] = sparse_data
    return normalize_input(out)
