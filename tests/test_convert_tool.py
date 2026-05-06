import subprocess
import sys
from pathlib import Path


def test_convert_tool_runs_when_called_as_script() -> None:
    repo = Path(__file__).resolve().parents[1]

    result = subprocess.run(
        [sys.executable, str(repo / "tools" / "convert_checkpoints.py"), "--help"],
        cwd=repo,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "Strip Lightning checkpoints" in result.stdout
