from pathlib import Path

from PIL import Image

from mlsp_submission.data import build_mlsp_manifest


def _write_png(path: Path, value: int = 1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", (4, 3), value).save(path)


def _write_common_files(root: Path, sparse: Path) -> None:
    (root / "Test_Data_Positions").mkdir(parents=True)
    (root / "Test_Radiation_Patterns").mkdir(parents=True)
    (root / "Test_Data_Positions" / "Positions_B1_Ant1_f1.csv").write_text(
        "Y,X,Azimuth\n1,2,90\n",
        encoding="utf-8",
    )
    (root / "Test_Radiation_Patterns" / "Ant1_Pattern.csv").write_text(
        "\n".join(["0"] * 360),
        encoding="utf-8",
    )
    _write_png(root / "Inputs" / "Task_2" / "B1_Ant1_f1_S0.png")
    _write_png(sparse / "sampledGT" / "B1_Ant1_f1_S0.png", value=80)


def test_build_mlsp_manifest_accepts_parent_sparse_root(tmp_path: Path) -> None:
    test_root = tmp_path / "test"
    sparse_root = tmp_path / "rate0p02"
    _write_common_files(test_root, sparse_root)

    rows = build_mlsp_manifest(
        test_root=test_root,
        sparse_root=sparse_root,
        task="Task_2",
        freqs_mhz=(868.0, 1800.0, 3500.0),
    )

    assert len(rows) == 1
    row = rows[0]
    assert row.file_name == "B1_Ant1_f1_S0.png"
    assert row.freq_mhz == 868.0
    assert row.sample_index == 0
    assert row.sparse_file == sparse_root / "sampledGT" / "B1_Ant1_f1_S0.png"


def test_build_mlsp_manifest_accepts_direct_sampledgt_sparse_root(tmp_path: Path) -> None:
    test_root = tmp_path / "test"
    sparse_parent = tmp_path / "rate0p5"
    _write_common_files(test_root, sparse_parent)

    rows = build_mlsp_manifest(
        test_root=test_root,
        sparse_root=sparse_parent / "sampledGT",
        task="Task_2",
        freqs_mhz=(868.0, 1800.0, 3500.0),
    )

    assert len(rows) == 1
    assert rows[0].sparse_file == sparse_parent / "sampledGT" / "B1_Ant1_f1_S0.png"


def test_build_mlsp_manifest_accepts_kaggle_style_position_dirs(tmp_path: Path) -> None:
    test_root = tmp_path / "Evaluation_Data_T2"
    sparse_root = tmp_path / "sampledGT"
    (test_root / "Positions").mkdir(parents=True)
    (test_root / "Radiation_Patterns").mkdir(parents=True)
    (test_root / "Positions" / "Positions_B1_Ant1_f1.csv").write_text(
        "Y,X,Azimuth\n1,2,90\n",
        encoding="utf-8",
    )
    (test_root / "Radiation_Patterns" / "Ant1_Pattern.csv").write_text(
        "\n".join(["0"] * 360),
        encoding="utf-8",
    )
    _write_png(test_root / "Inputs" / "Task_2" / "B1_Ant1_f1_S0.png")
    _write_png(sparse_root / "B1_Ant1_f1_S0.png", value=80)

    rows = build_mlsp_manifest(
        test_root=test_root,
        sparse_root=sparse_root,
        task="Task_2",
    )

    assert len(rows) == 1
    assert rows[0].position_file == test_root / "Positions" / "Positions_B1_Ant1_f1.csv"
    assert rows[0].radiation_pattern_file == test_root / "Radiation_Patterns" / "Ant1_Pattern.csv"
