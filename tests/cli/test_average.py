"""
Tests for subtomogram averaging.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from pathlib import Path

import numpy as np
import pytest

from tme.cli.average import accumulate, average
from tme.io import Density, Frame, PoseTable

GOLDEN = np.load(Path(__file__).with_name("average_golden.npz"))


def _pose_table():
    return PoseTable.from_arrays(
        translations=GOLDEN["translations"], angles=GOLDEN["rotations"]
    )


def _expected_average():
    out = np.zeros((12, 12, 12), dtype=np.float32)
    count = accumulate(out, GOLDEN["tomogram"], _pose_table())
    return out / count


@pytest.mark.parametrize("angle", [0, 90])
def test_normalized_particle_rotated_to_reference(angle):
    particle = np.zeros((5, 5, 5), dtype=np.float64)
    particle[1:-1, 1:-1, 1:-1] = np.arange(27).reshape(3, 3, 3) - 13
    original = particle.copy()
    pose_table = PoseTable.from_arrays([[2, 2, 2]], [[0, 0, angle]])
    out = np.zeros_like(particle)

    assert accumulate(out, particle, pose_table) == 1

    expected = (particle - particle.mean()) / particle.std()
    if angle:
        expected = np.rot90(expected, axes=(0, 1))
    np.testing.assert_allclose(out, expected, atol=1e-6)
    np.testing.assert_array_equal(particle, original)


@pytest.mark.parametrize(
    "center,added", [([1, 1, 1], 1), ([0, 0, 0], 1), ([-10, -10, -10], 0)]
)
def test_constant_and_empty_particles_zeroed(center, added):
    out = np.zeros((3, 3, 3), dtype=np.float32)
    pose_table = PoseTable.from_arrays([center], [[0, 0, 0]])
    assert accumulate(out, np.full((3, 3, 3), 7.0), pose_table) == added
    np.testing.assert_array_equal(out, 0)


def test_boundary_padding_stays_zero_after_normalization():
    particle = np.arange(27, dtype=np.float64).reshape(3, 3, 3)
    out = np.zeros_like(particle)
    accumulate(out, particle, PoseTable.from_arrays([[0, 0, 0]], [[0, 0, 0]]))
    valid = particle[:2, :2, :2]
    expected = np.zeros_like(particle)
    expected[1:, 1:, 1:] = (valid - valid.mean()) / valid.std()
    np.testing.assert_allclose(out, expected, atol=1e-6)


def test_out_of_box_particles_are_included():
    out = np.zeros((12, 12, 12), dtype=np.float32)
    assert accumulate(out, GOLDEN["tomogram"], _pose_table()) == 5


@pytest.mark.parametrize("invert", [False, True])
def test_average_preserves_spacing(tmp_path, invert):
    tomo = tmp_path / "tomo.mrc"
    stars = tmp_path / "particles.star"
    Density(GOLDEN["tomogram"]).to_file(str(tomo))
    _pose_table().to_file(str(stars))

    d = average([str(tomo)], [str(stars)], box_size=12, invert_target=invert)
    expected = _expected_average() * (-1 if invert else 1)
    assert np.allclose(d.data, expected, atol=1e-5)
    assert d.origin == (0.0, 0.0, 0.0)


@pytest.mark.parametrize(
    "convention",
    ["voxel", "centered_angstroms"],
)
def test_average_uses_star_space(tmp_path: Path, convention: str):
    spacing = np.array([1.5, 2.0, 3.0])
    tomogram = GOLDEN["tomogram"]
    centers = GOLDEN["translations"]
    tomo = tmp_path / "tomo.mrc"
    stars = tmp_path / "particles.star"
    Density(tomogram, spacing=spacing).to_file(str(tomo))
    coordinates = (
        centers
        if convention == "voxel"
        else (centers - np.divide(tomogram.shape, 2)) * spacing
    )
    _pose_table().replace(translations=coordinates, space=convention).to_file(
        str(stars)
    )

    result = average([str(tomo)], [str(stars)], box_size=12)

    np.testing.assert_allclose(result.data, _expected_average(), atol=1e-5)
    np.testing.assert_allclose(result.spacing, spacing)


def test_scaling_undoes_a_binned_pick(tmp_path):
    tomo = tmp_path / "tomo.mrc"
    Density(GOLDEN["tomogram"]).to_file(str(tomo))

    full = np.array([[16, 12, 12], [8, 6, 8]])
    angles = GOLDEN["rotations"][:2]
    PoseTable.from_arrays(translations=full, angles=angles).to_file(
        str(tmp_path / "a.star")
    )
    PoseTable.from_arrays(translations=full // 2, angles=angles).to_file(
        str(tmp_path / "b.star")
    )

    plain = average([str(tomo)], [str(tmp_path / "a.star")], box_size=12).data
    scaled = average(
        [str(tomo)], [str(tmp_path / "b.star")], box_size=12, scale=2.0
    ).data
    assert np.allclose(plain, scaled, atol=1e-6)

    unscaled = average([str(tomo)], [str(tmp_path / "b.star")], box_size=12).data
    assert not np.allclose(plain, unscaled, atol=1e-3)


def test_average_places_framed_picks_on_crop(tmp_path):
    target = Density(GOLDEN["tomogram"], spacing=2.0, origin=(10.0, 2.0, 4.0))
    nx, ny, nz = target.shape
    source = Frame((nx + 4, ny, nz), target.spacing, (2.0, 2.0, 4.0))
    picks = _pose_table().replace(
        frame=source, translations=GOLDEN["translations"] + (4, 0, 0)
    )
    tomo, stars = tmp_path / "cropped.mrc", tmp_path / "full.star"
    target.to_file(str(tomo))
    picks.to_file(str(stars))

    result = average([str(tomo)], [str(stars)], box_size=12)

    np.testing.assert_allclose(result.data, _expected_average(), atol=1e-5)


def test_two_tomograms_average_over_both(tmp_path):
    tomo, stars = tmp_path / "tomo.mrc", tmp_path / "particles.star"
    Density(GOLDEN["tomogram"]).to_file(str(tomo))
    _pose_table().to_file(str(stars))

    once = average([str(tomo)], [str(stars)], box_size=12).data
    twice = average([str(tomo)] * 2, [str(stars)] * 2, box_size=12).data
    assert np.allclose(once, twice, atol=1e-6)


def test_unpaired_inputs_are_rejected(tmp_path):
    with pytest.raises(ValueError):
        average(["a.mrc", "b.mrc"], ["a.star"], box_size=12)


def test_no_particles_raises():
    with pytest.raises(ValueError):
        average([], [], box_size=12)


def test_normalization_standardizes_each_particle():
    tomogram = GOLDEN["tomogram"]
    pose_table = _pose_table()
    plain = np.zeros((12, 12, 12), dtype=np.float32)
    accumulate(plain, tomogram, pose_table)

    scaled = np.zeros((12, 12, 12), dtype=np.float32)
    accumulate(scaled, 5.0 * tomogram + 3.0, pose_table)

    assert np.allclose(plain, scaled, atol=1e-4)


def test_particle_reads_preserve_rotation_pairing(monkeypatch):
    import importlib

    module = importlib.import_module("tme.cli.average")
    read = module.read_box
    calls = []

    def tracked(reader, origin, shape, **kwargs):
        calls.append(tuple(origin))
        return read(reader, origin, shape, **kwargs)

    monkeypatch.setattr(module, "read_box", tracked)
    out = np.zeros((12, 12, 12), dtype=np.float32)
    count = accumulate(out, GOLDEN["tomogram"], _pose_table())
    np.testing.assert_array_equal(calls, np.rint(GOLDEN["translations"] - 6))
    assert count == 5
    calls.clear()
    separate = np.zeros_like(out)
    for index in range(len(_pose_table())):
        accumulate(separate, GOLDEN["tomogram"], _pose_table()[index])
    np.testing.assert_allclose(out, separate, atol=1e-6)


def test_particles_outside_tomograms_rejected(tmp_path):
    tomo, star = tmp_path / "tomo.mrc", tmp_path / "far.star"
    Density(GOLDEN["tomogram"]).to_file(str(tomo))
    PoseTable.from_arrays([[500, 500, 500]], [[0, 0, 0]]).to_file(str(star))
    with pytest.raises(ValueError):
        average([str(tomo)], [str(star)], box_size=12)
