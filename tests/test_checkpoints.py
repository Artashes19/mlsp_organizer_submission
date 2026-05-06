from pathlib import Path

import torch

from mlsp_submission.checkpoints import load_sharded_state_dict, save_sharded_state_dict


def test_sharded_state_dict_round_trip_with_manifest(tmp_path: Path) -> None:
    state = {
        "layer1.weight": torch.arange(12, dtype=torch.float32).reshape(3, 4),
        "layer2.bias": torch.tensor([1.5, -2.0], dtype=torch.float32),
    }

    manifest_path = save_sharded_state_dict(
        state,
        output_dir=tmp_path / "weights",
        model_name="tiny",
        max_shard_bytes=64,
    )

    loaded = load_sharded_state_dict(manifest_path)

    assert set(loaded) == set(state)
    for key, tensor in state.items():
        assert torch.equal(loaded[key], tensor)
    assert manifest_path.name == "tiny.json"
    assert all(path.stat().st_size < 5000 for path in (tmp_path / "weights").glob("*.pt"))
