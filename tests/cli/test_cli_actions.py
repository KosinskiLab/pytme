"""
Tests for the renamed-flag actions and the help formatter.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import argparse

import pytest

from tme.cli import _common as cli


def _parser():
    parser = argparse.ArgumentParser(prog="t", formatter_class=cli.HelpFormatter)
    parser.add_argument("--input", "-i", "--input-file", action=cli.RenamedAction)
    parser.add_argument(
        "--tilt-file", "--tilt-angles", nargs="+", action=cli.AliasedAction
    )
    parser.add_argument("--lowpass", type=float)
    return parser


def test_help_handles_python_313_deprecation_attribute():
    parser = _parser()
    for action in parser._actions:
        action.deprecated = False
    text = parser.format_help()
    assert "--input-file" not in text and "--tilt-angles" not in text


def test_old_option_parses_without_deprecation_marker():
    parser = _parser()
    for action in parser._actions:
        action.deprecated = False
    args = parser.parse_args(["--input-file", "x", "--tilt-angles", "a"])
    assert args.input == "x" and args.tilt_file == ["a"]


@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "0", "-1"])
def test_positive_value_rejects_nonfinite(value):
    with pytest.raises(argparse.ArgumentTypeError):
        cli.check_positive(value)


@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_bounded_value_rejects_nonfinite(value):
    with pytest.raises(argparse.ArgumentTypeError):
        cli.check_bounded_dtype(float, min_val=0)(value)
    with pytest.raises(argparse.ArgumentTypeError):
        cli.check_bounded_dtype(float)(value)


@pytest.mark.parametrize("value", ["2", "2,0,1", "2,2", "3,0", "x,0"])
def test_wedge_axes_are_two_distinct_axes(value):
    with pytest.raises(argparse.ArgumentTypeError):
        cli.check_wedge_axes(value)
    assert cli.check_wedge_axes("2,0") == (2, 0)
