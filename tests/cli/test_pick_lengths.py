"""
Tests for the Å length flags of ``pytme pick``.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import mrcfile
import numpy as np
import pytest

from tme._testing.fixtures import match_result
from tme.cli.pick import _core_radius, _inscribed_radius, parse_args
from tme.io import PoseTable
from tme.io.serialize import serialize

SPACING = 5.0
A, B, C, D = (24, 24, 24), (24, 24, 30), (24, 24, 14), (5, 24, 24)


def _template(side=32, radius=8):
    grid = np.indices((side,) * 3) - side // 2
    return (np.sqrt((grid**2).sum(0)) <= radius).astype(np.float32)


def _rod(side=32, radius=4, half=12):
    grid = np.indices((side,) * 3) - side // 2
    inside = (np.sqrt(grid[0] ** 2 + grid[1] ** 2) <= radius) & (
        np.abs(grid[2]) <= half
    )
    return inside.astype(np.float32)


def _source(tmp_path, spacing=SPACING, template=None):
    with mrcfile.new(str(tmp_path / "template.mrc"), overwrite=True) as handle:
        handle.set_data(_template() if template is None else template)
        handle.voxel_size = SPACING

    shape = (48, 48, 48)
    scores = np.zeros(shape, dtype=np.float32)
    for peak, value in zip((A, B, C, D), (1.0, 0.9, 0.8, 0.7)):
        scores[peak] = value

    data = match_result(
        scores,
        np.zeros(shape, dtype=np.int32),
        np.eye(3, dtype=np.float32)[None],
        spacing=spacing,
        target_path=str(tmp_path / "target.mrc"),
        template_path=str(tmp_path / "template.mrc"),
    )
    out = tmp_path / "source.hdf5"
    serialize(data=data, filename=str(out))
    return out


def _run(pytme, tmp_path, *extra, template=None):
    return pytme(
        "pick",
        "--input",
        str(_source(tmp_path, template=template)),
        "--min-score",
        "0.5",
        "--n-peaks",
        "10",
        "--output",
        str(tmp_path / "picks.star"),
        *extra,
        cwd=tmp_path,
    )


def _picks(pytme, tmp_path, *extra, template=None):
    result = _run(pytme, tmp_path, *extra, template=template)
    assert result.returncode == 0, result.stderr
    picks = PoseTable.from_file(str(tmp_path / "picks.star")).translations
    return sorted(tuple(int(round(x)) for x in row) for row in picks)


@pytest.mark.parametrize(
    "angstrom, voxels, expected", [(32, 6, {A, B, C}), (35, 7, {A, C})]
)
def test_exclusion_radius_matches_voxel_spelling(
    tmp_path, angstrom, voxels, expected, pytme
):
    edge = ("--edge-distance", "0")

    picks = _picks(pytme, tmp_path, "--exclusion-radius", str(angstrom), *edge)

    assert picks == _picks(pytme, tmp_path, "--min-distance", str(voxels), *edge)
    assert set(picks) == expected | {D}


def test_edge_distance_matches_voxel_spelling(tmp_path, pytme):
    min_distance = ("--min-distance", "2")

    picks = _picks(pytme, tmp_path, "--edge-distance", str(8 * SPACING), *min_distance)

    assert picks == _picks(
        pytme, tmp_path, "--min-boundary-distance", "8", *min_distance
    )
    assert set(picks) == {A, B, C}


def test_default_exclusion_radius_is_inscribed_radius(tmp_path, pytme):
    radius = _inscribed_radius(_template(), None)
    assert radius > 5

    picks = _picks(pytme, tmp_path)

    assert picks == _picks(pytme, tmp_path, "--min-distance", str(radius))
    assert B not in picks


def test_pick_rejects_mismatched_template_mask(tmp_path, pytme):
    path = tmp_path / "mask.mrc"
    with mrcfile.new(path) as handle:
        handle.set_data(np.ones((3, 3, 3), dtype=np.float32))
        handle.voxel_size = SPACING

    result = _run(pytme, tmp_path, "--template-mask", str(path))
    assert result.returncode == 1
    assert not (tmp_path / "picks.star").exists()


def test_default_keeps_neighbours_beside_an_elongated_template(tmp_path, pytme):
    rod = _rod()
    assert _inscribed_radius(rod, None) < 6 < _core_radius(rod, None)
    assert B in _picks(pytme, tmp_path, template=rod)


def test_edge_distance_wins_over_mask_edges(tmp_path, pytme):
    min_distance = ("--min-distance", "2")

    masked = _picks(pytme, tmp_path, "--mask-edges", *min_distance)
    explicit = _picks(
        pytme, tmp_path, "--mask-edges", "--edge-distance", "0", *min_distance
    )

    assert D not in masked
    assert explicit == _picks(pytme, tmp_path, *min_distance)
    assert D in explicit


def test_both_spellings_are_rejected(tmp_path):
    argv = ["--input", str(_source(tmp_path)), "--n-peaks", "1", "--output", "p.star"]
    with pytest.raises(SystemExit):
        parse_args([*argv, "--min-distance", "3", "--exclusion-radius", "15"])
