"""
Tests for ``check_symmetry``.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import argparse

import pytest

from tme.cli._common import check_symmetry


@pytest.mark.parametrize(
    "value, expected",
    [("C4", "C4"), ("d2", "D2"), ("t", "T"), ("O", "O"), ("i", "I")],
)
def test_check_symmetry_accepts_scipy_rotation_groups(value, expected):
    assert check_symmetry(value) == expected


@pytest.mark.parametrize("value", ["", "C0", "D-1", "X5", "I2"])
def test_check_symmetry_rejects_invalid_rotation_groups(value):
    with pytest.raises(argparse.ArgumentTypeError):
        check_symmetry(value)
