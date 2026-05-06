from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mlsp_submission.checkpoints import extract_network_state, save_sharded_state_dict


def convert_checkpoint(source: Path, output_dir: Path, model_name: str, max_shard_mb: int) -> Path:
    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    state = extract_network_state(checkpoint)
    return save_sharded_state_dict(
        state,
        output_dir=output_dir / model_name,
        model_name=model_name,
        max_shard_bytes=max_shard_mb * 1_000_000,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Strip Lightning checkpoints to sharded network weights.")
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output-dir", default=Path("checkpoints"), type=Path)
    parser.add_argument("--model-name", required=True, choices=["128M", "256M"])
    parser.add_argument("--max-shard-mb", default=90, type=int)
    args = parser.parse_args()
    manifest = convert_checkpoint(args.source, args.output_dir, args.model_name, args.max_shard_mb)
    print(manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
