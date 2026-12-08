"""
Tests for the boundary radius of ``pytme pick``.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import mrcfile
import numpy as np
import pytest

from tme._testing.fixtures import match_result
from tme.cli.pick import _core_radius
from tme.io.serialize import serialize


def _ball(shape, center, radius, value=1.0):
    grid = np.indices(shape).astype(float)
    distance = np.sqrt(sum((grid[i] - center[i]) ** 2 for i in range(len(shape))))
    return np.where(distance <= radius, value, 0.0).astype(np.float32)


def _rod(shape, half_length, radius, axis):
    grid = np.indices(shape).astype(float)
    center = np.floor_divide(shape, 2)
    offset = np.stack([grid[i] - center[i] for i in range(len(shape))])
    unit = np.divide(axis, np.linalg.norm(axis))
    along = sum(offset[i] * unit[i] for i in range(len(shape)))
    across = np.sqrt(np.maximum((offset**2).sum(0) - along**2, 0))
    keep = (np.abs(along) <= half_length) & (across <= radius)
    return keep.astype(np.float32)


def _centered_ball(side, radius):
    return _ball((side,) * 3, (side // 2,) * 3, radius)


def _radius(template, mask=None):
    return _core_radius(template, mask)


def test_padding_the_box_does_not_move_the_radius():
    radii = [_radius(_centered_ball(side, 10)) for side in (24, 40, 80, 128)]

    assert radii == [radii[0]] * len(radii)
    assert radii[0] == pytest.approx(10, abs=1)


def test_core_excludes_faint_halo():
    template = _centered_ball(80, 10) + _ball((80,) * 3, (40,) * 3, 30, value=1e-4)

    assert _radius(template) == pytest.approx(10, abs=1)


@pytest.mark.parametrize("side", [24, 25, 31])
def test_core_excludes_ringing_of_either_sign(side):
    rng = np.random.default_rng(side)
    ringing = 0.002 * rng.choice([-1.0, 1.0], size=(side,) * 3)
    template = _centered_ball(side, 6) + ringing.astype(np.float32)

    assert _radius(template) == pytest.approx(6, abs=1)


def test_radius_ignores_faint_edge_ringing():
    side = 24
    grid = np.indices((side,) * 3) - side // 2
    template = np.exp(-np.sum(grid**2, axis=0) / (2 * 2.5**2)).astype(np.float32)
    template[side // 2, :, side // 2] += 0.055 * np.where(np.arange(side) % 2, 1, -1)

    assert _radius(template) <= 8


def test_corner_density_radius_exceeds_half_box():
    template = np.ones((64, 64, 16), dtype=np.float32)

    assert _radius(template) > np.ceil(64 / 2)


def test_radius_covers_diagonal_rod():
    template = _rod((64,) * 3, 20, 4, (1, 1, 1))

    assert 20 <= _radius(template) <= 21


def test_radius_measured_from_box_center():
    template = _ball((80,) * 3, (52, 40, 40), 10)

    assert _radius(template) == pytest.approx(22, abs=1)


def test_template_mask_defines_core():
    template = _centered_ball(64, 5)
    mask = _centered_ball(64, 20)

    assert _radius(template, mask) == pytest.approx(20, abs=1)


def test_radius_uses_absolute_density():
    template = _centered_ball(64, 5) - _centered_ball(64, 20) * 0.5

    expected = _radius(np.abs(template))
    assert expected == pytest.approx(20, abs=1)
    assert _radius(template) == expected
    assert _radius(-template) == expected


def test_empty_template_radius_defaults_to_half_box():
    assert _radius(np.zeros((32, 40, 16), np.float32)) == np.ceil(40 / 2)


def _padded_match_output(tmp_path, target_shape=(48, 48, 48), template_side=32):
    template = _centered_ball(template_side, 4)
    with mrcfile.new(str(tmp_path / "template.mrc"), overwrite=True) as handle:
        handle.set_data(template)
        handle.voxel_size = 1.0

    scores = np.zeros(target_shape, dtype=np.float32)
    scores[8, 24, 24], scores[24, 24, 24] = 1.0, 0.9

    data = match_result(
        scores,
        np.zeros(target_shape, dtype=np.int32),
        np.eye(3, dtype=np.float32)[None],
        target_path=str(tmp_path / "target.mrc"),
        template_path=str(tmp_path / "template.mrc"),
    )
    out = tmp_path / "source.hdf5"
    serialize(data=data, filename=str(out))
    return out


def test_mask_edges_preserves_core_safe_peak(tmp_path, pytme):
    from tme.io import PoseTable

    result = pytme(
        "pick",
        "--input",
        str(_padded_match_output(tmp_path)),
        "--mask-edges",
        "--min-score",
        "0.5",
        "--n-peaks",
        "5",
        "--output",
        str(tmp_path / "picks.star"),
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr

    scores = PoseTable.from_file(str(tmp_path / "picks.star")).columns["_pytmeScore"]
    assert sorted(np.round(np.asarray(scores, float), 3)) == [0.9, 1.0]


def _pick(pytme, tmp_path, source, *extra):
    return pytme(
        "pick",
        "--input",
        str(source),
        "--min-score",
        "0.5",
        "--n-peaks",
        "5",
        "--output",
        str(tmp_path / "picks.star"),
        *extra,
        cwd=tmp_path,
    )


def test_missing_stored_template_error(tmp_path, pytme):
    source = _padded_match_output(tmp_path)
    (tmp_path / "template.mrc").rename(tmp_path / "moved.mrc")

    result = _pick(pytme, tmp_path, source)

    assert result.returncode == 1
    assert "Traceback" not in result.stderr


def test_template_override_handles_moved_file(tmp_path, pytme):
    source = _padded_match_output(tmp_path)
    (tmp_path / "template.mrc").rename(tmp_path / "moved.mrc")

    result = _pick(pytme, tmp_path, source, "--template", str(tmp_path / "moved.mrc"))

    assert result.returncode == 0, result.stderr
    assert (tmp_path / "picks.star").exists()
