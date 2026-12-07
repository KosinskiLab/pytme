"""
Tests for the shared file name and compression helpers.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import gzip

import pytest

from tme.io._files import is_gzipped, strip_gz


@pytest.mark.parametrize(
    "name,expected", [("a.mrc.gz", "a.mrc"), ("a.MRC.GZ", "a.MRC"), ("a.mrc", "a.mrc")]
)
def test_strip_gz(name, expected):
    assert strip_gz(name) == expected


@pytest.mark.parametrize(
    "name,compressed", [("a.mrc.gz", True), ("a.mrc", False), ("a.pdb.GZ", True)]
)
def test_gzip_suffix_matches_content(tmp_path, name, compressed):
    path = tmp_path / name
    path.write_bytes(gzip.compress(b"data") if compressed else b"data")
    assert is_gzipped(str(path)) is compressed


@pytest.mark.parametrize("name,compressed", [("a.mrc", True), ("a.mrc.gz", False)])
def test_gzip_suffix_mismatch_rejected(tmp_path, name, compressed):
    path = tmp_path / name
    path.write_bytes(gzip.compress(b"data") if compressed else b"data")
    with pytest.raises(ValueError):
        is_gzipped(str(path))
