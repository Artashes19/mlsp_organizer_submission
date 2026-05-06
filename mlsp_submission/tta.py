from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

import torch

TensorTransform = Callable[[torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class TTATransform:
    name: str
    augment: TensorTransform
    invert: TensorTransform


def _identity(x: torch.Tensor) -> torch.Tensor:
    return x


def _rot90(k: int) -> TensorTransform:
    def transform(x: torch.Tensor) -> torch.Tensor:
        return torch.rot90(x, k=k, dims=(-2, -1))

    return transform


def _flip(dim: int) -> TensorTransform:
    def transform(x: torch.Tensor) -> torch.Tensor:
        return torch.flip(x, dims=(dim,))

    return transform


def _hflip_then_rot90(k: int) -> TTATransform:
    def augment(x: torch.Tensor) -> torch.Tensor:
        return torch.rot90(torch.flip(x, dims=(-1,)), k=k, dims=(-2, -1))

    def invert(x: torch.Tensor) -> torch.Tensor:
        return torch.flip(torch.rot90(x, k=-k, dims=(-2, -1)), dims=(-1,))

    return TTATransform(name=f"hflip_rot{90 * k}", augment=augment, invert=invert)


def transform_names_for_preset(preset: str | None) -> list[str]:
    if preset is None:
        return []
    normalized = str(preset).strip().lower()
    if normalized in {"", "none", "off", "false", "0"}:
        return []
    if normalized in {"all", "d4", "rotations_flips"}:
        return [
            "identity",
            "rot90",
            "rot180",
            "rot270",
            "hflip",
            "hflip_rot90",
            "hflip_rot180",
            "hflip_rot270",
        ]
    return [part for part in normalized.split(",") if part]


def _make_transform(name: str) -> TTATransform:
    normalized = name.strip().lower()
    if normalized in {"identity", "none"}:
        return TTATransform("identity", _identity, _identity)
    if normalized == "rot90":
        return TTATransform("rot90", _rot90(1), _rot90(-1))
    if normalized == "rot180":
        return TTATransform("rot180", _rot90(2), _rot90(-2))
    if normalized == "rot270":
        return TTATransform("rot270", _rot90(3), _rot90(-3))
    if normalized == "hflip":
        return TTATransform("hflip", _flip(-1), _flip(-1))
    if normalized == "vflip":
        return TTATransform("vflip", _flip(-2), _flip(-2))
    if normalized == "hflip_rot90":
        return _hflip_then_rot90(1)
    if normalized == "hflip_rot180":
        return _hflip_then_rot90(2)
    if normalized == "hflip_rot270":
        return _hflip_then_rot90(3)
    raise ValueError(f"Unknown TTA transform: {name}")


class TensorTTAPipeline:
    def __init__(self, transforms: Sequence[TTATransform]) -> None:
        self.transforms = list(transforms)
        if not self.transforms:
            raise ValueError("TensorTTAPipeline requires at least one transform")

    @property
    def names(self) -> list[str]:
        return [transform.name for transform in self.transforms]

    def predict(self, inputs: torch.Tensor, predict_fn: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
        total: torch.Tensor | None = None
        for transform in self.transforms:
            pred = transform.invert(predict_fn(transform.augment(inputs))).float()
            total = pred if total is None else total + pred
        if total is None:
            raise RuntimeError("TTA pipeline has no transforms")
        return total / float(len(self.transforms))


def build_tta_pipeline_from_preset(preset: str | None) -> TensorTTAPipeline | None:
    transforms = [_make_transform(name) for name in transform_names_for_preset(preset)]
    if not transforms:
        return None
    seen: set[str] = set()
    deduped: list[TTATransform] = []
    for transform in transforms:
        if transform.name not in seen:
            seen.add(transform.name)
            deduped.append(transform)
    return TensorTTAPipeline(deduped)
