"""
Tests for ``pytme utils align``.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from pathlib import Path

import mrcfile
import numpy as np
import pytest

from tme.io import Density, Frame, PoseTable

REPO = Path(__file__).resolve().parent.parent.parent
ORIGIN = (13.0, 7.0, 5.0)
SPACING = 5.0
BOX = 10
CENTRE = (20.0, 18.0, 16.0)
SECOND_CENTRE = (31.0, 25.0, 22.0)
ANGLES = ((30.0, 20.0, 10.0), (-15.0, 40.0, 25.0))


def _template(path):
    from tme._testing.fixtures import blob_template

    array = blob_template(BOX, seed=8, ndim=3)
    with mrcfile.new(str(path), overwrite=True) as handle:
        handle.set_data(np.asarray(array, dtype=np.float32))
        handle.voxel_size = SPACING
    return array


FRAME = Frame((44, 42, 40), SPACING, ORIGIN)


def _write_star(path, translations, frame=FRAME, convention="voxel", angles=None):
    if angles is None:
        angles = np.zeros((len(translations), 3))
    ori = PoseTable.from_arrays(
        translations=np.asarray(translations, dtype=np.float32),
        angles=np.asarray(angles, dtype=np.float32),
        frame=frame,
    )
    if convention == "centered_angstroms":
        ori = ori.to_centered_angstroms()
    ori.to_file(str(path))


@pytest.mark.parametrize("convention", ["voxel", "centered_angstroms"])
def test_align_density_uses_star_pose(tmp_path, convention, pytme):
    template = _template(tmp_path / "template.mrc")
    picks = tmp_path / "picks.star"
    _write_star(picks, [CENTRE], convention=convention)

    result = pytme(
        "utils",
        "align",
        "--poses",
        str(picks),
        "-i",
        str(tmp_path / "template.mrc"),
        "-o",
        str(tmp_path / "aligned"),
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr

    d = Density.from_file(str(tmp_path / "aligned_0.mrc"))
    # Matches are reported at the anchor shape // 2, see Geometry.anchor.
    center = np.floor_divide(template.shape, 2)
    expected = np.add(ORIGIN, np.multiply(np.subtract(CENTRE, center), SPACING))
    assert np.allclose(d.origin, expected, atol=1e-3)


def test_align_density_offsets_anchor_by_template_spacing(tmp_path, pytme):
    template = _template(tmp_path / "template.mrc")
    picks = tmp_path / "binned.star"
    binned = Frame((22, 21, 20), 2 * SPACING, ORIGIN)
    _write_star(picks, [np.divide(CENTRE, 2)], frame=binned)

    result = pytme(
        "utils",
        "align",
        "--poses",
        str(picks),
        "-i",
        str(tmp_path / "template.mrc"),
        "-o",
        str(tmp_path / "aligned"),
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr

    d = Density.from_file(str(tmp_path / "aligned_0.mrc"))
    center = np.floor_divide(template.shape, 2)
    expected = np.subtract(
        np.add(ORIGIN, np.multiply(CENTRE, SPACING)), np.multiply(center, SPACING)
    )
    assert np.allclose(d.origin, expected, atol=1e-3)


def test_align_places_an_atomic_model(tmp_path, pytme):
    from tme.io import Structure

    cif = REPO / "tests" / "data" / "Structures" / "5khe.cif"
    picks = tmp_path / "picks.star"
    _write_star(picks, [CENTRE, SECOND_CENTRE], angles=ANGLES)

    swapped = tmp_path / "swapped.star"
    _write_star(swapped, [SECOND_CENTRE, CENTRE], angles=ANGLES[::-1])

    for pose_path, prefix in ((picks, "aligned"), (swapped, "swapped")):
        result = pytme(
            "utils",
            "align",
            "--poses",
            str(pose_path),
            "-i",
            str(cif),
            "-o",
            str(tmp_path / prefix),
            cwd=tmp_path,
        )
        assert result.returncode == 0, result.stderr

    for index, translation in enumerate((CENTRE, SECOND_CENTRE)):
        placed = Structure.from_file(str(tmp_path / f"aligned_{index}.cif"))
        expected = np.add(np.multiply(translation, SPACING), ORIGIN)
        assert np.allclose(placed.center_of_mass(), expected, atol=1e-2)

        other = Structure.from_file(str(tmp_path / f"swapped_{1 - index}.cif"))
        assert np.allclose(placed.atom_coordinate, other.atom_coordinate, atol=1e-2)


def test_align_requires_star_frame(tmp_path, pytme):
    _template(tmp_path / "template.mrc")
    picks = tmp_path / "picks.star"
    _write_star(picks, [CENTRE], frame=None)

    result = pytme(
        "utils",
        "align",
        "--poses",
        str(picks),
        "-i",
        str(tmp_path / "template.mrc"),
        "-o",
        str(tmp_path / "aligned"),
        cwd=tmp_path,
    )
    assert result.returncode != 0
    assert not (tmp_path / "aligned_0.mrc").exists()
