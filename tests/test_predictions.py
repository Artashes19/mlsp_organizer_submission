from pathlib import Path
import zipfile

import numpy as np
from PIL import Image

from mlsp_submission.predict import denormalize_prediction_to_uint8, zip_pngs_flat


def test_denormalize_prediction_to_uint8_uses_out_norm_and_clips() -> None:
    pred = np.array([[-1.0, 0.5, 2.0]], dtype=np.float32)

    out = denormalize_prediction_to_uint8(pred, out_norm=160.0, max_pred_db=200.0)

    assert out.dtype == np.uint8
    assert out.tolist() == [[0, 80, 200]]


def test_zip_pngs_flat_has_no_containing_folder(tmp_path: Path) -> None:
    png_dir = tmp_path / "pngs"
    png_dir.mkdir()
    Image.new("L", (2, 2), 1).save(png_dir / "b.png")
    Image.new("L", (2, 2), 2).save(png_dir / "a.png")
    zip_path = tmp_path / "predictions.zip"

    count = zip_pngs_flat(png_dir, zip_path)

    assert count == 2
    with zipfile.ZipFile(zip_path) as zf:
        assert zf.namelist() == ["a.png", "b.png"]
        assert all("/" not in name for name in zf.namelist())
