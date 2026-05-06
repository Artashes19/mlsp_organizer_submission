from __future__ import annotations

import argparse
import csv
import logging
import sys
import zipfile
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
import torchvision.transforms.functional as TF
from torchvision.transforms.functional import InterpolationMode

from .channel_config import OUT_NORM
from .checkpoints import load_sharded_state_dict
from .data import ManifestRow, build_mlsp_manifest, prepare_model_input
from .model import build_model
from .tta import TensorTTAPipeline, build_tta_pipeline_from_preset

log = logging.getLogger("mlsp_submission")


def denormalize_prediction_to_uint8(
    pred: np.ndarray,
    out_norm: float = OUT_NORM,
    max_pred_db: float | None = None,
) -> np.ndarray:
    if pred.ndim == 3:
        pred = pred.squeeze(0)
    pred_db = pred.astype(np.float32, copy=False) * float(out_norm)
    if max_pred_db is not None:
        pred_db = np.minimum(pred_db, float(max_pred_db))
    return np.clip(pred_db, 0.0, 255.0).astype(np.uint8)


def zip_pngs_flat(png_dir: Path, zip_path: Path) -> int:
    png_paths = sorted(Path(png_dir).glob("*.png"))
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for png_path in png_paths:
            zf.write(png_path, arcname=png_path.name)
    return len(png_paths)


def checkpoint_manifest_path(repo_root: Path, checkpoint: str) -> Path:
    return repo_root / "checkpoints" / checkpoint / f"{checkpoint}.json"


def load_model(checkpoint: str, device: torch.device, repo_root: Path | None = None) -> torch.nn.Module:
    root = repo_root or Path(__file__).resolve().parents[1]
    manifest_path = checkpoint_manifest_path(root, checkpoint)
    state = load_sharded_state_dict(manifest_path)
    model = build_model()
    incompatible = model.load_state_dict(state, strict=False)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            "Checkpoint does not match model. "
            f"missing={incompatible.missing_keys[:5]} unexpected={incompatible.unexpected_keys[:5]}"
        )
    model.eval().to(device)
    return model


def choose_device(requested: str) -> torch.device:
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested, but CUDA is not available")
        return torch.device("cuda")
    if requested == "auto" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def predict_tensor(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    with torch.inference_mode():
        x = inputs.unsqueeze(0).to(device, non_blocking=True)
        if device.type == "cuda":
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                return model(x).squeeze(0)
        return model(x).squeeze(0)


def predict_sample(
    model: torch.nn.Module,
    row: ManifestRow,
    device: torch.device,
    tta: TensorTTAPipeline | None,
) -> np.ndarray:
    inputs, meta = prepare_model_input(row)
    if tta is None:
        pred = predict_tensor(model, inputs, device)
    else:
        pred = tta.predict(
            inputs=inputs,
            predict_fn=lambda augmented: predict_tensor(model, augmented, device),
        )
    pred = TF.resize(
        pred.unsqueeze(0),
        (int(meta["orig_h"]), int(meta["orig_w"])),
        interpolation=InterpolationMode.BILINEAR,
    ).squeeze(0)
    return pred.detach().float().cpu().numpy()


def write_csv_rows(csv_path: Path, predictions: Sequence[tuple[str, np.ndarray]], out_norm: float) -> None:
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["ID", "PL"])
        for file_name, pred in predictions:
            base = Path(file_name).stem
            if pred.ndim == 3:
                pred = pred.squeeze(0)
            h, w = pred.shape
            pred_db = pred * float(out_norm)
            for pixel_idx in range(h * w):
                row = pixel_idx // w
                col = pixel_idx % w
                writer.writerow([f"{base}_{pixel_idx}", round(float(pred_db[row, col]), 1)])


def run_prediction(
    test_root: Path,
    sparse_root: Path,
    output_dir: Path,
    checkpoint: str,
    rate: str,
    task: str,
    device_name: str,
    tta_preset: str,
    max_pred_db: float | None,
    limit: int | None = None,
    repo_root: Path | None = None,
) -> Path:
    device = choose_device(device_name)
    rows = build_mlsp_manifest(test_root=test_root, sparse_root=sparse_root, task=task)
    if limit is not None:
        rows = rows[:limit]
    output_dir.mkdir(parents=True, exist_ok=True)
    png_dir = output_dir / f"png_{checkpoint}_{_rate_label(rate)}"
    png_dir.mkdir(parents=True, exist_ok=True)
    for old_png in png_dir.glob("*.png"):
        old_png.unlink()

    model = load_model(checkpoint=checkpoint, device=device, repo_root=repo_root)
    tta = build_tta_pipeline_from_preset(tta_preset)
    log.info("checkpoint=%s samples=%d device=%s tta=%s", checkpoint, len(rows), device, tta.names if tta else "none")
    predictions_for_csv: list[tuple[str, np.ndarray]] = []
    for row in tqdm(rows, desc=f"Predict {checkpoint} rate {rate}"):
        pred = predict_sample(model, row=row, device=device, tta=tta)
        predictions_for_csv.append((row.file_name, pred))
        image = denormalize_prediction_to_uint8(pred, out_norm=OUT_NORM, max_pred_db=max_pred_db)
        Image.fromarray(image, mode="L").save(png_dir / row.file_name)

    csv_path = output_dir / f"predictions_mlsp_rate{_rate_label(rate)}_{checkpoint}.csv"
    write_csv_rows(csv_path, predictions_for_csv, out_norm=OUT_NORM)
    zip_path = output_dir / f"predictions_mlsp_rate{_rate_label(rate)}_{checkpoint}.zip"
    count = zip_pngs_flat(png_dir, zip_path)
    if count != len(rows):
        raise RuntimeError(f"Expected {len(rows)} PNGs, zipped {count}")
    log.info("wrote %s and %s", zip_path, csv_path)
    return zip_path


def _rate_label(rate: str) -> str:
    return str(rate).replace(".", "p").replace("%", "")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate MLSP full-test predictions from organizer paths.")
    parser.add_argument("--test-root", required=True, type=Path, help="Organizer test root containing Inputs/Task_2")
    parser.add_argument("--sparse-root", required=True, type=Path, help="Sparse sample root or sampledGT directory")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--checkpoint", default="all", choices=["128M", "256M", "all"])
    parser.add_argument("--rate", required=True, help="Sparse rate label, e.g. 0.02 or 0.5")
    parser.add_argument("--task", default="Task_2")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--tta", default="d4")
    parser.add_argument("--max-pred-db", type=float, default=None)
    parser.add_argument("--limit", type=int, default=None, help="Optional smoke-test limit")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    checkpoints = ["128M", "256M"] if args.checkpoint == "all" else [args.checkpoint]
    for checkpoint in checkpoints:
        run_prediction(
            test_root=args.test_root,
            sparse_root=args.sparse_root,
            output_dir=args.output_dir,
            checkpoint=checkpoint,
            rate=args.rate,
            task=args.task,
            device_name=args.device,
            tta_preset=args.tta,
            max_pred_db=args.max_pred_db,
            limit=args.limit,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
