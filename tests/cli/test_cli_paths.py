"""
Tests for ``ensure_directory``.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from tme.cli._common import ensure_directory


def test_missing_directory_created(tmp_path):
    output = tmp_path / "run" / "nested" / "result.hdf5"

    assert ensure_directory(str(output)) == str(output)
    assert output.parent.is_dir()

    output.write_bytes(b"")
    assert output.is_file()


def test_bare_filename_preserved(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    assert ensure_directory("result.hdf5") == "result.hdf5"
    assert [p.name for p in tmp_path.iterdir()] == []


def test_existing_directory_accepted(tmp_path):
    output = tmp_path / "run" / "result.hdf5"
    ensure_directory(str(output))
    ensure_directory(str(output))

    assert output.parent.is_dir()


def test_prefix_creates_parent_directory(tmp_path):
    prefix = tmp_path / "run" / "tomo7"
    ensure_directory(str(prefix))

    assert (tmp_path / "run").is_dir()
    assert not prefix.exists()
