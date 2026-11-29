"""Smoke tests: no imaging data and no external neuroimaging tools needed."""

import py_compile
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
PY_FILES = sorted(REPO.glob("*.py"))
ENTRY_POINTS = [
    "b0_correction.py",
    "brain_extraction.py",
    "process_eddy.py",
    "run_reg_mni.py",
    "run_dtifit_dipy.py",
    "run_final_qc.py",
    "dti_qc.py",
]


@pytest.mark.parametrize("path", PY_FILES, ids=lambda p: p.name)
def test_python_syntax(path):
    py_compile.compile(str(path), doraise=True)


def test_slurm_script_syntax():
    result = subprocess.run(["bash", "-n", str(REPO / "run_topup.slurm")], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.fixture
def repo_copy(tmp_path):
    """Copy of the scripts whose config.py writes outputs and logs inside tmp_path."""
    for path in PY_FILES:
        shutil.copy(path, tmp_path)
    config = tmp_path / "config.py"
    text = config.read_text()
    text = re.sub(r'^OUTPUT_DIR = .*$', f'OUTPUT_DIR = "{tmp_path / "out"}"', text, flags=re.M)
    text = re.sub(r'^LOG_DIR = .*$', f'LOG_DIR = "{tmp_path / "logs"}"', text, flags=re.M)
    config.write_text(text)
    return tmp_path


@pytest.mark.parametrize("script", ENTRY_POINTS)
def test_help(script, repo_copy):
    result = subprocess.run([sys.executable, script, "--help"], cwd=repo_copy,
                            capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "usage:" in result.stdout.lower()
