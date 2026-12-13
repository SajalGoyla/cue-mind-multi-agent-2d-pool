"""scripts/unzip_raw_logs.py restores logs, keeps existing files and refuses unsafe paths."""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import unzip_raw_logs as U  # noqa: E402


def make_zip(path: Path, files: dict[str, str]) -> Path:
    with zipfile.ZipFile(path, "w") as z:
        for name, text in files.items():
            z.writestr(name, text)
    return path


def test_restores_then_keeps_existing_files(tmp_path, monkeypatch):
    monkeypatch.setattr(U, "ROOT", tmp_path)
    archive = make_zip(tmp_path / "raw_logs_demo.zip", {"results/x/raw/g1.jsonl": "{}\n"})
    assert U.unzip(archive) == (1, 0)
    assert (tmp_path / "results/x/raw/g1.jsonl").read_text() == "{}\n"
    assert U.unzip(archive) == (0, 1)


def test_refuses_paths_outside_the_target(tmp_path, monkeypatch):
    monkeypatch.setattr(U, "ROOT", tmp_path / "repo")
    archive = make_zip(tmp_path / "raw_logs_bad.zip", {"../evil.txt": "x"})
    with pytest.raises(ValueError, match="unsafe path"):
        U.unzip(archive)
    assert not (tmp_path / "evil.txt").exists()
