from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms.functional as TF
from torchvision.transforms.functional import InterpolationMode

from .channel_config import (
    INITIAL_PIXEL_SIZE_M,
    INPUT_DISTANCE_CHANNEL,
    INPUT_REFLECTANCE_CHANNEL,
    INPUT_TRANSMITTANCE_CHANNEL,
    MIN_DISTANCE_M,
    TARGET_SIZE,
)
from .featurizer import RadarSample, featurize

SAMPLE_RE = re.compile(r"^B(?P<building>\d+)_Ant(?P<antenna>\d+)_f(?P<freq>\d+)_S(?P<sample>\d+)\.png$")


@dataclass(frozen=True)
class ManifestRow:
    file_name: str
    building: int
    antenna: int
    sample_index: int
    freq_index: int
    freq_mhz: float
    input_file: Path
    position_file: Path
    radiation_pattern_file: Path
    sparse_file: Path


def resolve_sparse_file(sparse_root: Path, file_name: str) -> Path:
    direct = sparse_root / file_name
    if direct.is_file():
        return direct
    nested = sparse_root / "sampledGT" / file_name
    if nested.is_file():
        return nested
    raise FileNotFoundError(
        f"Sparse sample not found for {file_name}. Checked {direct} and {nested}."
    )


def build_mlsp_manifest(
    test_root: Path,
    sparse_root: Path,
    task: str = "Task_2",
    freqs_mhz: Sequence[float] = (868.0, 1800.0, 3500.0),
) -> list[ManifestRow]:
    test_root = Path(test_root)
    sparse_root = Path(sparse_root)
    test_root = _resolve_test_root(test_root, task)
    input_dir = test_root / "Inputs" / task
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    positions_dir = _first_existing_dir(test_root, ("Test_Data_Positions", "Positions"))
    radiation_dir = _first_existing_dir(test_root, ("Test_Radiation_Patterns", "Radiation_Patterns"))

    rows: list[ManifestRow] = []
    for input_file in sorted(input_dir.glob("*.png")):
        match = SAMPLE_RE.match(input_file.name)
        if not match:
            continue
        building = int(match.group("building"))
        antenna = int(match.group("antenna"))
        freq_index = int(match.group("freq"))
        sample_index = int(match.group("sample"))
        if freq_index < 1 or freq_index > len(freqs_mhz):
            raise RuntimeError(f"No frequency MHz configured for {input_file.name}")

        position_file = positions_dir / f"Positions_B{building}_Ant{antenna}_f{freq_index}.csv"
        radiation_file = radiation_dir / f"Ant{antenna}_Pattern.csv"
        if not position_file.is_file():
            raise FileNotFoundError(f"Position file not found: {position_file}")
        if not radiation_file.is_file():
            raise FileNotFoundError(f"Radiation pattern file not found: {radiation_file}")

        rows.append(
            ManifestRow(
                file_name=input_file.name,
                building=building,
                antenna=antenna,
                sample_index=sample_index,
                freq_index=freq_index,
                freq_mhz=float(freqs_mhz[freq_index - 1]),
                input_file=input_file,
                position_file=position_file,
                radiation_pattern_file=radiation_file,
                sparse_file=resolve_sparse_file(sparse_root, input_file.name),
            )
        )
    if not rows:
        raise RuntimeError(f"No PNG samples found in {input_dir}")
    return rows


def _resolve_test_root(test_root: Path, task: str) -> Path:
    if (test_root / "Inputs" / task).is_dir():
        return test_root
    for child_name in ("Evaluation_Data_T2", "Evaluation_Data_T1"):
        candidate = test_root / child_name
        if (candidate / "Inputs" / task).is_dir():
            return candidate
    return test_root


def _first_existing_dir(root: Path, names: Sequence[str]) -> Path:
    for name in names:
        candidate = root / name
        if candidate.is_dir():
            return candidate
    checked = ", ".join(str(root / name) for name in names)
    raise FileNotFoundError(f"None of these directories exist: {checked}")


def prepare_model_input(row: ManifestRow) -> tuple[torch.Tensor, dict[str, object]]:
    sample = _read_sample(row)
    orig_h, orig_w = sample.h, sample.w
    sample = _pad_sample(sample)
    sample = _resize_sample(sample, TARGET_SIZE)
    input_tensor = featurize(sample)
    meta = {
        "file_name": row.file_name,
        "orig_h": orig_h,
        "orig_w": orig_w,
        "pixel_size": INITIAL_PIXEL_SIZE_M,
    }
    return input_tensor, meta


def _read_sample(row: ManifestRow) -> RadarSample:
    input_img = _read_image_chw(row.input_file)
    if input_img.shape[0] < 3:
        padded = torch.zeros((3, input_img.shape[1], input_img.shape[2]), dtype=torch.float32)
        padded[: input_img.shape[0]] = input_img
        input_img = padded
    input_img[INPUT_DISTANCE_CHANNEL].clamp_min_(MIN_DISTANCE_M)
    _, height, width = input_img.shape
    x_ant, y_ant, azimuth = _read_position(row.position_file, row.sample_index)
    radiation = torch.from_numpy(np.genfromtxt(row.radiation_pattern_file, delimiter=",").astype(np.float32)).flatten()
    sparse_img = _read_image_chw(row.sparse_file)[0]
    floor_plan = (
        (input_img[INPUT_REFLECTANCE_CHANNEL] > 0)
        | (input_img[INPUT_TRANSMITTANCE_CHANNEL] > 0)
    ).to(torch.float32)
    return RadarSample(
        file_name=row.file_name,
        h=height,
        w=width,
        x_ant=float(x_ant),
        y_ant=float(y_ant),
        azimuth=float(azimuth),
        freq_mhz=row.freq_mhz,
        input_img=input_img,
        radiation_pattern=radiation,
        mask=torch.ones((height, width), dtype=torch.float32),
        floor_plan=floor_plan,
        sparse_img=sparse_img,
    )


def _read_image_chw(path: Path) -> torch.Tensor:
    arr = np.array(Image.open(path), copy=True)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    if arr.shape[2] == 4:
        arr = arr[:, :, :3]
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))).float()


def _read_position(path: Path, sample_index: int) -> tuple[float, float, float]:
    with path.open("r", newline="", encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))
    if sample_index >= len(rows):
        raise RuntimeError(f"Position row {sample_index} missing in {path}")
    row = rows[sample_index]
    return float(row["Y"]), float(row["X"]), float(row["Azimuth"])


def _pad_sample(sample: RadarSample) -> RadarSample:
    pad_left = int(max(0, -sample.x_ant))
    pad_right = int(max(0, sample.x_ant - (sample.w - 1)))
    pad_top = int(max(0, -sample.y_ant))
    pad_bottom = int(max(0, sample.y_ant - (sample.h - 1)))
    if not any((pad_left, pad_right, pad_top, pad_bottom)):
        return sample
    padding = (pad_left, pad_right, pad_top, pad_bottom)
    sample.input_img = F.pad(sample.input_img.unsqueeze(0), padding, value=0).squeeze(0)
    sample.mask = F.pad(sample.mask.unsqueeze(0), padding, value=0).squeeze(0)
    sample.floor_plan = F.pad(sample.floor_plan.unsqueeze(0), padding, value=0).squeeze(0)
    if sample.sparse_img is not None:
        sample.sparse_img = F.pad(sample.sparse_img.unsqueeze(0), padding, value=0).squeeze(0)
    sample.x_ant += pad_left
    sample.y_ant += pad_top
    sample.h = int(sample.input_img.shape[1])
    sample.w = int(sample.input_img.shape[2])
    return sample


def _resize_sample(sample: RadarSample, target_size: int) -> RadarSample:
    scale_x = target_size / sample.w
    scale_y = target_size / sample.h
    new_size = (target_size, target_size)
    reflectance = TF.resize(
        sample.input_img[0:1],
        new_size,
        interpolation=InterpolationMode.BILINEAR,
    )
    transmittance = TF.resize(
        sample.input_img[1:2],
        new_size,
        interpolation=InterpolationMode.BILINEAR,
    )
    distance = TF.resize(
        sample.input_img[INPUT_DISTANCE_CHANNEL : INPUT_DISTANCE_CHANNEL + 1],
        new_size,
        interpolation=InterpolationMode.BILINEAR,
    ).clamp_min(MIN_DISTANCE_M)
    resized_input = torch.zeros(
        (sample.input_img.shape[0], target_size, target_size),
        dtype=torch.float32,
    )
    resized_input[0:1] = reflectance
    resized_input[1:2] = transmittance
    resized_input[INPUT_DISTANCE_CHANNEL : INPUT_DISTANCE_CHANNEL + 1] = distance
    sample.input_img = resized_input
    sample.input_img[INPUT_DISTANCE_CHANNEL].clamp_min_(MIN_DISTANCE_M)
    sample.mask = TF.resize(
        sample.mask.unsqueeze(0),
        new_size,
        interpolation=InterpolationMode.BILINEAR,
    ).squeeze(0)
    sample.floor_plan = TF.resize(
        sample.floor_plan.unsqueeze(0),
        new_size,
        interpolation=InterpolationMode.BILINEAR,
    ).squeeze(0)
    if sample.sparse_img is not None:
        sample.sparse_img = TF.resize(
            sample.sparse_img.unsqueeze(0),
            new_size,
            interpolation=InterpolationMode.NEAREST,
        ).squeeze(0)
    sample.x_ant = int(sample.x_ant * scale_x)
    sample.y_ant = int(sample.y_ant * scale_y)
    sample.h = target_size
    sample.w = target_size
    return sample
