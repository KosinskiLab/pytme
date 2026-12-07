"""
Tests for the ``--tilt-file`` flag.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import argparse

import pytest

from tme.cli import _common as cli


@pytest.fixture
def files(tmp_path):
    angles = tmp_path / "ts.tlt"
    angles.write_text("-30.0 1 0.0\n0.0 2 2.0\n30.0 3 4.0\n")
    ctf = tmp_path / "ts_CTF.txt"
    ctf.write_text("# dummy\n")
    return str(angles), str(ctf)


def _parser():
    """As refine builds it."""
    parser = argparse.ArgumentParser()
    cli.add_filter_arguments(parser)
    return parser


def _legacy_parser():
    """As match builds it, with the v0.3.4 spellings."""
    parser = argparse.ArgumentParser()
    cli._add_tilt_file_argument(parser.add_argument_group("Filters"))
    return parser


def test_tilt_file_takes_several_paths(files):
    angles, ctf = files
    args = _parser().parse_args(["--tilt-file", angles, ctf])
    assert args.tilt_file == [angles, ctf]


@pytest.mark.parametrize("spelling", ["--tilt-angles", "--ctf-file"])
def test_legacy_tilt_flags_parse_and_warn(files, spelling):
    angles, _ = files
    with pytest.warns(FutureWarning):
        args = _legacy_parser().parse_args([spelling, angles])
    assert args.tilt_file == [angles]


def test_split_tilt_pair_accumulates_across_aliases(files):
    angles, ctf = files
    with pytest.warns(FutureWarning):
        args = _legacy_parser().parse_args(["--tilt-angles", angles, "--ctf-file", ctf])
    assert args.tilt_file == [angles, ctf]


def test_missing_file_rejected_during_parse(tmp_path):
    with pytest.raises(SystemExit):
        _parser().parse_args(["--tilt-file", str(tmp_path / "absent.tlt")])


def test_default_list_isolated_per_parse(files):
    angles, _ = files
    parser = _parser()
    parser.parse_args(["--tilt-file", angles])
    assert parser.parse_args([]).tilt_file == []
