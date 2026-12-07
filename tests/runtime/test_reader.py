"""
Tests for reading boxes from the target.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import numpy as np
import pytest

from tme.runtime.reader import read_box, read_boxes

# Odd extents and an asymmetric box, so no axis can stand in for another.
EXTENT = (9, 7, 11)
SHAPE = (4, 3, 5)


def _target():
    return np.arange(np.prod(EXTENT), dtype=np.float32).reshape(EXTENT)


def test_read_box_fills_outside_target():
    target = _target()
    box, inside = read_box(target, (-2, 1, 3), SHAPE, fill=-1.0)
    assert box.shape == SHAPE and box.dtype == np.float32
    assert not inside
    assert np.all(box[:2] == -1.0)
    assert np.array_equal(box[2:], target[0:2, 1:4, 3:8])


def test_read_box_fills_high_boundary():
    target = _target()
    box, inside = read_box(target, (2, 1, 8), SHAPE, fill=-1.0)
    assert not inside
    assert np.all(box[..., 3:] == -1.0)
    assert np.array_equal(box[..., :3], target[2:6, 1:4, 8:11])


def test_read_box_pads_symmetrically():
    target = _target()
    box, inside = read_box(target, (-2, 1, 3), SHAPE, edge="symmetric")
    assert not inside
    want = np.pad(target[0:2, 1:4, 3:8], ((2, 0), (0, 0), (0, 0)), mode="symmetric")
    assert np.array_equal(box, want)


def test_read_box_symmetric_padding_requires_overlap():
    with pytest.raises(ValueError):
        read_box(_target(), (30, 1, 3), SHAPE, edge="symmetric")
    box, inside = read_box(_target(), (2, 1, 3), SHAPE, edge="symmetric")
    assert inside and np.array_equal(box, _target()[2:6, 1:4, 3:8])


def test_read_box_outside_target_uses_fill():
    box, inside = read_box(_target(), (30, 30, 30), SHAPE, fill=0.5)
    assert not inside and np.all(box == 0.5)


def test_read_boxes_stack_and_validity_flags():
    target = _target()
    stack, inside = read_boxes(target, [(2, 1, 3), (-2, 1, 3)], SHAPE, fill=0.0)
    assert stack.shape == (2, *SHAPE)
    assert inside.tolist() == [True, False]
    assert np.array_equal(stack[0], target[2:6, 1:4, 3:8])
    assert np.all(stack[1][:2] == 0.0)


def test_read_boxes_slices_each_box():
    seen = []

    class Recording:
        shape = EXTENT

        def __getitem__(self, region):
            seen.append(region)
            return _target()[region]

    origins = [(2, 1, 3), (0, 0, 0), (5, 4, 6)]
    read_boxes(Recording(), origins, SHAPE)
    assert sorted(seen, key=lambda box: tuple(s.start for s in box)) == [
        tuple(slice(o, o + s) for o, s in zip(origin, SHAPE))
        for origin in sorted(origins)
    ]


def test_read_boxes_empty_origins():
    stack, inside = read_boxes(_target(), np.zeros((0, 3), int), SHAPE)
    assert stack.shape == (0, *SHAPE) and inside.shape == (0,)


@pytest.mark.parametrize("origin,shape", [((2, 1), SHAPE), ((2, 1, 3), SHAPE[:2])])
def test_read_box_rejects_rank_mismatch(origin, shape):
    with pytest.raises(ValueError, match="same rank"):
        read_box(_target(), origin, shape)


def test_read_box_rejects_unknown_edge_mode():
    with pytest.raises(ValueError, match="edge="):
        read_box(_target(), (2, 1, 3), SHAPE, edge="wrap")


def test_box_origin_rounds_and_preserves_negatives():
    from tme.runtime.reader import box_origin

    # 3.5 - 1 = 2.5 and 2.5 - 5 = -2.5 both land on the even neighbour.
    origins = box_origin([[10.7, 3.5, 0.2], [2.5, -0.6, 9.0]], (5, 1, 4))
    assert origins.dtype == np.int64
    assert origins.tolist() == [[6, 2, -4], [-2, -2, 5]]


def test_box_origin_accepts_offset_or_anchor():
    from tme.core.evaluate.frame import anchor_offset
    from tme.core.geometry import Geometry, anchor
    from tme.runtime.reader import box_origin

    geom = Geometry.build((40, 40, 40), (9, 9, 9))
    position = np.array([[20.2, 20.2, 20.2]])
    want = np.rint(position - np.asarray(anchor_offset(geom))).astype(np.int64)
    assert np.array_equal(box_origin(position, anchor_offset(geom)), want)
    assert np.array_equal(
        box_origin(position, anchor((9, 9, 9))), np.rint(position - 4)
    )


@pytest.mark.parametrize("origin", [(-7,), (-3,), (5,), (-6,)])
def test_symmetric_padding_uses_full_target(origin):
    target = np.arange(8, dtype=np.float32)
    box, _ = read_box(target, origin, (8,), edge="symmetric")

    width = 2 * len(target)
    padded = np.pad(target, (width, width), mode="symmetric")
    start = origin[0] + width
    assert np.array_equal(box, padded[start : start + 8])
