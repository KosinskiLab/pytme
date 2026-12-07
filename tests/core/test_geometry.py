"""
Tests for ``Geometry``, ``next_fast_len`` and ``target_padding``.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import pytest

from tme.core.geometry import Geometry, anchor, next_fast_len, target_padding


def _is_7_smooth(n: int) -> bool:
    for factor in (2, 3, 5, 7):
        while n % factor == 0:
            n //= factor
    return n == 1


def test_next_fast_len_is_minimal():
    for n in range(1, 1500):
        out = next_fast_len(n)
        assert out >= n, n
        assert _is_7_smooth(out), n
        assert not any(_is_7_smooth(k) for k in range(n, out)), n


def test_padded_fast_shape_covers_convolution():
    g = Geometry.build((50, 40, 60), (10, 10, 10), pad_target=True)
    assert all(f >= c for f, c in zip(g.fast_shape, (59, 49, 69)))


def test_unpadded_fast_shape_wraps_target():
    g = Geometry.build((50, 40, 60), (10, 10, 10))
    assert all(t <= f < t + 9 for f, t in zip(g.fast_shape, (50, 40, 60)))


def test_oversized_template_fits():
    g = Geometry.build((8, 8, 8), (12, 12, 12))
    assert all(f >= 12 for f in g.fast_shape)


def test_geometry_is_hashable_and_value_equal():
    a = Geometry.build((32, 32, 32), (8, 8, 8))
    b = Geometry.build((32, 32, 32), (8, 8, 8))
    assert a == b and hash(a) == hash(b)


@pytest.mark.parametrize("template", [(8, 7, 6), (9, 9, 9), (12, 10, 8)])
def test_read_padding_totals_template_size_minus_one(template):
    low, high = target_padding(template, True)
    assert all(l + h == t - 1 for l, h, t in zip(low, high, template))
    assert all(x >= 0 for x in low + high)


def test_read_padding_reaches_anchor():
    assert target_padding((8, 7), True) == ((4, 3), (3, 3))
    assert target_padding((8, 7), True)[0] == anchor((8, 7))
    assert target_padding((8, 7), False) == ((0, 0), (0, 0))


@pytest.mark.parametrize("box", [4, 5, 8, 60])
def test_extraction_removes_anchor_offset(box):
    import numpy as np

    from tme.core.geometry import anchor
    from tme.runtime.reader import box_origin

    geom = Geometry.build((60,) * 3, (box,) * 3, pad_target=True)
    corner = np.asarray([[10, 11, 12]])
    reported = corner + np.asarray(geom.anchor)
    assert np.array_equal(box_origin(reported, anchor((box,) * 3)), corner)


def test_anchor_defines_coordinate_convention():
    from tme.core.geometry import anchor

    assert anchor((10, 11, 12)) == (5, 5, 6)
    assert anchor((1,)) == (0,)
    geom = Geometry.build((40, 40, 40), (10, 11, 12))
    assert geom.anchor == anchor((10, 11, 12))
    assert anchor([7, 8]) == (3, 4)
