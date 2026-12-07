"""
Tests for ``is_score_volume``.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from collections import namedtuple

import numpy as np
import pytest

from tme._testing.fixtures import match_result
from tme.cli import _common as cli

SHAPE = (4, 5, 6)


def _meta():
    meta_type = namedtuple("Result", ("target_origin", "spacing", "arguments"))
    return meta_type(np.zeros(3), np.ones(3), None)


def _volume():
    return match_result(
        np.zeros(SHAPE, np.float32), np.zeros(SHAPE, np.int32), np.eye(3)[None]
    )


def test_max_over_rotations_is_score_volume():
    assert cli.is_score_volume(_volume())


@pytest.mark.parametrize(
    "fields, values",
    (
        (("score", "position", "index"), (np.zeros(5), np.zeros((5, 3)), np.zeros(5))),
        (("score", "mean_square"), (np.zeros(5), np.zeros(()))),
    ),
    ids=("peaks", "pose_max"),
)
def test_other_reducers_are_not_score_volumes(fields, values):
    other = namedtuple("Result", (*fields, "metadata"))
    assert not cli.is_score_volume(other(*values, _meta()))


def _renamed(volume):
    wrong = namedtuple("Result", tuple(f"f{i}" for i in range(len(volume))))
    return wrong(*volume)


def _without_metadata(volume):
    without = namedtuple("Result", tuple(f for f in volume._fields if f != "metadata"))
    return without(*(getattr(volume, f) for f in without._fields))


@pytest.mark.parametrize(
    "mangle",
    [
        pytest.param(_renamed, id="right-arity-wrong-names"),
        pytest.param(list, id="bare-list"),
        pytest.param(tuple, id="bare-tuple"),
        pytest.param(_without_metadata, id="no-metadata"),
        pytest.param(
            lambda v: v._replace(
                scores=np.zeros(5, np.float32), rotation_index=np.zeros(5, np.int32)
            ),
            id="one-dimensional-scores",
        ),
        pytest.param(
            lambda v: v._replace(rotation_index=np.zeros((2, 2), np.int32)),
            id="rotation-index-of-another-shape",
        ),
        pytest.param(
            lambda v: v._replace(rotations=np.zeros(9)), id="rotations-not-a-table"
        ),
        pytest.param(
            lambda v: v._replace(rotations={0: np.eye(3), 1: np.eye(3)}),
            id="rotations-a-mapping",
        ),
    ],
)
def test_malformed_result_is_not_score_volume(mangle):
    assert not cli.is_score_volume(mangle(_volume()))
