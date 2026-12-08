"""
Tests for converting Å length flags to voxels.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import argparse
import warnings

import numpy as np
import pytest

from tme.cli._common import to_voxels, voxel_alias


@pytest.mark.parametrize("spacing", [7.84, 6.8, 1.5, 5.0])
@pytest.mark.parametrize("count", [3, 10, 20, 25, 37])
def test_exact_products_convert_back(spacing, count):
    assert to_voxels(count * spacing, spacing) == count


def test_per_axis_lengths():
    np.testing.assert_array_equal(to_voxels((10, 20, 30), (1, 2, 3)), (10, 10, 10))


def _parse(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--old-length", type=float)
    parser.add_argument("--new-length", type=float)
    args = parser.parse_args(argv)
    voxel_alias(parser, args, "--old-length", "--new-length")
    return args


def test_old_spelling_warns():
    with pytest.warns(FutureWarning):
        args = _parse(["--old-length", "3"])
    assert args.old_length == 3


def test_both_spellings_error():
    with pytest.raises(SystemExit):
        _parse(["--old-length", "3", "--new-length", "3"])


def test_new_spelling_is_silent():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        args = _parse(["--new-length", "3"])
    assert args.new_length == 3
