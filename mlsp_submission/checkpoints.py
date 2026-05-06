from __future__ import annotations

import json
from pathlib import Path

import torch


def _tensor_bytes(tensor: torch.Tensor) -> int:
    return int(tensor.numel() * tensor.element_size())


def extract_network_state(raw_checkpoint: dict) -> dict[str, torch.Tensor]:
    raw_state = raw_checkpoint.get("state_dict", raw_checkpoint)
    has_network_prefix = any(str(key).startswith("_network.") for key in raw_state)
    state: dict[str, torch.Tensor] = {}
    for key, value in raw_state.items():
        if not isinstance(value, torch.Tensor):
            continue
        clean_key = str(key)
        if has_network_prefix:
            if not clean_key.startswith("_network."):
                continue
            clean_key = clean_key[len("_network.") :]
        state[clean_key] = value.detach().cpu()
    if not state:
        raise RuntimeError("No tensor weights found in checkpoint")
    return state


def save_sharded_state_dict(
    state: dict[str, torch.Tensor],
    output_dir: Path,
    model_name: str,
    max_shard_bytes: int = 90_000_000,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    shards: list[dict[str, object]] = []
    current: dict[str, torch.Tensor] = {}
    current_bytes = 0
    shard_index = 0

    def flush() -> None:
        nonlocal current, current_bytes, shard_index
        if not current:
            return
        shard_name = f"{model_name}-{shard_index:03d}.pt"
        torch.save(current, output_dir / shard_name)
        shards.append(
            {
                "file": shard_name,
                "keys": sorted(current),
                "bytes": current_bytes,
            }
        )
        current = {}
        current_bytes = 0
        shard_index += 1

    for key in sorted(state):
        tensor = state[key].detach().cpu()
        size = _tensor_bytes(tensor)
        if current and current_bytes + size > max_shard_bytes:
            flush()
        current[key] = tensor
        current_bytes += size
    flush()

    manifest = {
        "format": "mlsp_submission_sharded_state_dict_v1",
        "model_name": model_name,
        "shards": shards,
    }
    manifest_path = output_dir / f"{model_name}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


def load_sharded_state_dict(manifest_path: Path, map_location: str = "cpu") -> dict[str, torch.Tensor]:
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") != "mlsp_submission_sharded_state_dict_v1":
        raise RuntimeError(f"Unsupported checkpoint manifest format: {manifest_path}")

    state: dict[str, torch.Tensor] = {}
    for shard in manifest["shards"]:
        shard_path = manifest_path.parent / str(shard["file"])
        if not shard_path.is_file():
            raise FileNotFoundError(f"Checkpoint shard missing: {shard_path}")
        shard_state = torch.load(shard_path, map_location=map_location, weights_only=False)
        overlap = set(state).intersection(shard_state)
        if overlap:
            raise RuntimeError(f"Duplicate keys in checkpoint shards: {sorted(overlap)[:5]}")
        state.update(shard_state)
    if not state:
        raise RuntimeError(f"No weights loaded from {manifest_path}")
    return state
