"""Check the published recomputation command in a checkout without the external A handoff."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize(("target", "error"), [
    ("review-01", "Restore the original development-failure inventory"),
    ("outputs/reproduction/reports/development-failure-analysis/review-01",
     "Restore the original development-failure inventory"),
    ("outputs/reproduction/summary/review-01", "Output must be a direct child"),
])
def test_published_command_checks_destination_and_inputs_before_writing(tmp_path, target, error):
    root = Path(__file__).resolve().parents[1]
    script = Path("outputs/reproduction/summary/development-failure-analysis/generate.py")
    (tmp_path / script.parent).mkdir(parents=True)
    (tmp_path / "pyproject.toml").touch()
    shutil.copyfile(root / script, tmp_path / script)
    result = subprocess.run([sys.executable, str(script), "--output-dir", target], cwd=tmp_path,
                            text=True, capture_output=True)
    assert result.returncode != 0
    assert error in result.stderr
    assert not (tmp_path / "outputs/reproduction/reports").exists()
