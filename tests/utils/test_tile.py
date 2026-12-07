"""
Tests for boxes cut from a shape.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import itertools

import numpy as np
import pytest

from tme.utils.tile import clip_box, grow, tile


@pytest.mark.parametrize("n", [1, 2, 6, 7, 50, 64, 101])
@pytest.mark.parametrize("size", [1, 2, 3, 7, 8, 13, 30, 64])
def test_aligned_boxes_cover_axis_with_equal_shapes(n, size):
    size = min(size, n)
    boxes = tile((n,), (size,), aligned=True)
    starts = np.array([box[0].start for box in boxes])
    stops = np.array([box[0].stop for box in boxes])

    assert np.all(starts >= 0) and np.all(stops <= n)
    assert set(stops - starts) == {size}

    covered = np.zeros(n, bool)
    for start, stop in zip(starts, stops):
        covered[start:stop] = True
    assert covered.all()


def test_axes_are_tiled_independently_into_a_grid():
    shape, size = (50, 9, 6), (2, 9, 3)
    boxes = tile(shape, size, aligned=True)
    per_axis = [tile((n,), (b,), aligned=True) for n, b in zip(shape, size)]
    want = [tuple(b[0] for b in combo) for combo in itertools.product(*per_axis)]
    assert list(boxes) == want


def test_tile_cuts_the_last_box_at_the_edge():
    assert [box[0] for box in tile((10,), (4,))] == [
        slice(0, 4),
        slice(4, 8),
        slice(8, 10),
    ]


def test_tile_covers_each_voxel_once():
    shape = (7, 9, 5)
    count = np.zeros(shape, int)
    for box in tile(shape, (3, 4, 5)):
        count[box] += 1
    assert np.all(count == 1)


@pytest.mark.parametrize("step,starts", [(3, [0, 3, 6]), (4, [0, 4, 6])])
def test_aligned_tile_ends_the_last_box_at_the_edge(step, starts):
    boxes = tile((10,), (4,), (step,), aligned=True)
    assert [box[0].start for box in boxes] == starts
    assert all(box[0].stop - box[0].start == 4 for box in boxes)


def test_aligned_tile_rejects_a_box_larger_than_the_shape():
    with pytest.raises(ValueError):
        tile((3,), (4,), (1,), aligned=True)


EXTENT = (9, 7, 11)
SHAPE = (4, 3, 5)


@pytest.mark.parametrize(
    "start,src,dst,missing",
    [
        (2, slice(2, 6), slice(0, 4), (0, 0)),
        (-3, slice(0, 1), slice(3, 4), (3, 0)),
        (7, slice(7, 9), slice(0, 2), (0, 2)),
    ],
    ids=["inside", "past the low face", "past the high face"],
)
def test_clip_box_overlap_and_missing_counts(start, src, dst, missing):
    got_src, got_dst, got_missing = clip_box((start, 1, 3), SHAPE, EXTENT)
    assert got_src == (src, slice(1, 4), slice(3, 8))
    assert got_dst == (dst, slice(0, 3), slice(0, 5))
    assert got_missing == (missing, (0, 0), (0, 0))


@pytest.mark.parametrize("start,missing", [(20, (0, 4)), (-10, (4, 0))])
def test_clip_box_outside_axis_is_all_missing(start, missing):
    src, dst, got = clip_box((start, 1, 3), SHAPE, EXTENT)
    assert np.arange(EXTENT[0])[src[0]].size == 0
    assert dst[0].stop == dst[0].start
    assert got[0] == missing


def test_grow_widens_within_the_shape():
    box = (slice(1, 4), slice(5, 6))
    assert grow(box, 2, (10, 7)) == (slice(0, 6), slice(3, 7))
