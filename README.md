# MLSP Organizer Submission

Minimal inference repo for the MLSP sampling-assisted pathloss evaluation.

The organizer provides:
- a test root with `Inputs/Task_2`, plus either `Test_Data_Positions`/`Test_Radiation_Patterns` or Kaggle-style `Positions`/`Radiation_Patterns`
- a sparse-measurement root for one regime, either the `sampledGT` directory itself or its parent

The script writes denormalized prediction PNGs and a flat zip. It also writes a Kaggle-style CSV with `ID,PL` rows for convenience.

## Setup

Use a Python environment with PyTorch installed. The training environment used for this package was:

```bash
pip install -r requirements.txt
```

## Run

Generate predictions for both bundled checkpoints:

```bash
python -m mlsp_submission.predict \
  --test-root /path/to/test \
  --sparse-root /path/to/rate0p02 \
  --rate 0.02 \
  --output-dir outputs/rate0p02 \
  --checkpoint all \
  --device cuda
```

For the 0.5% sparse regime:

```bash
python -m mlsp_submission.predict \
  --test-root /path/to/test \
  --sparse-root /path/to/rate0p5 \
  --rate 0.5 \
  --output-dir outputs/rate0p5 \
  --checkpoint all \
  --device cuda
```

Expected outputs:
- `predictions_mlsp_rate0p02_128M.zip`
- `predictions_mlsp_rate0p02_256M.zip`
- matching `.csv` files with the same stem

The zip archives contain PNG files directly at the archive root, not inside a folder.

## Options

- `--checkpoint 128M`, `--checkpoint 256M`, or `--checkpoint all`
- `--task Task_2` by default
- `--tta d4` by default, matching the evaluation runs
- `--device auto`, `cpu`, or `cuda`
- `--limit N` for a quick smoke test

Predictions are resized back to each original input image size, denormalized with `out_norm=160`, and saved as 8-bit dB PNGs.

## Checkpoints

The original Lightning checkpoints were stripped to network weights only and sharded into files below GitHub's 100 MB file limit.

Source checkpoints:
- 128M: `ckpt_target_000128000000_step_00071112_samples_000128000000.ckpt`
- 256M: `ckpt_target_000256000000_step_00042224_samples_000256000000.ckpt`
