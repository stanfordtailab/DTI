"""Tests of the session helpers in utilities.py."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utilities import get_sessions, is_session_folder  # noqa: E402


def test_is_session_folder_matches_dates_only():
    assert is_session_folder("2021-03-15")
    assert not is_session_folder("ses-01")
    assert not is_session_folder("2021-3-15")
    assert not is_session_folder("2021-03-15_extra")


def test_get_sessions_lists_only_session_directories(tmp_path):
    (tmp_path / "2021-03-15").mkdir()
    (tmp_path / "2022-01-02").mkdir()
    (tmp_path / "anat").mkdir()
    (tmp_path / "2023-05-06").write_text("a file, not a folder")
    assert sorted(get_sessions(str(tmp_path))) == ["2021-03-15", "2022-01-02"]
