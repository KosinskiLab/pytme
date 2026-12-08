"""
Tests for STAR pose round trips and matching seed coordinate conversion.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tme.cli.match import _constraint_seeds
from tme.io import Frame, PoseTable
from tme.rotations import euler_to_matrix


@pytest.mark.parametrize("convention", ["voxel", "centered_angstroms"])
@pytest.mark.parametrize("scaling", [None, 2.0])
@pytest.mark.parametrize("offset", [None, 2.0])
def test_seed_coordinate_conversion_precedes_scaling(
    tmp_path: Path, convention: str, scaling: float | None, offset: float | None
):
    shape, sampling = (32, 30, 28), np.array([1.5, 2.0, 3.0])
    centers = np.array([[8.0, 10.0, 12.0], [12.0, 11.0, 10.0]])
    angles = np.array([[0.0, 0.0, 0.0], [0.0, 90.0, 0.0]])
    table = PoseTable.from_arrays(translations=centers, angles=angles)
    if convention == "centered_angstroms":
        table = table.to_centered_angstroms(Frame(shape, sampling))
    path = tmp_path / "seeds.star"
    table.to_file(str(path))
    args = SimpleNamespace(
        constraints=str(path),
        orientations_uncertainty=(2, 3, 4),
        coordinate_scale=1.0 if scaling is None else scaling,
        orientations_offset=offset,
    )

    positions, rotations, radius, unique = _constraint_seeds(
        args, Frame(shape, sampling)
    )

    expected_rotations = euler_to_matrix(angles, seq="ZYZ")
    expected = centers * (1.0 if scaling is None else scaling)
    if offset is not None:
        expected += np.einsum("nji,j->ni", expected_rotations, [0, 0, 1]) * offset
    np.testing.assert_array_equal(positions, expected.astype(np.int32))
    np.testing.assert_allclose(rotations, expected_rotations, atol=1e-6)
    assert radius == (2, 3, 4)
    assert unique is False


def test_seeds_past_the_cropped_target_are_dropped(tmp_path: Path):
    centers = np.array([[8.0, 10.0, 12.0], [8.0, 10.0, 20.0]])
    path = tmp_path / "seeds.star"
    PoseTable.from_arrays(translations=centers, angles=np.zeros((2, 3))).to_file(
        str(path)
    )
    args = SimpleNamespace(
        constraints=str(path),
        orientations_uncertainty=(4, 4, 4),
        coordinate_scale=1.0,
        orientations_offset=None,
    )

    positions, _, radius, _ = _constraint_seeds(args, Frame((16, 16, 16), 1.0), 2.0)

    np.testing.assert_array_equal(positions, [[4, 5, 6]])
    assert radius == (2, 2, 2)


@pytest.mark.parametrize(
    "convention",
    ["voxel", "centered_angstroms"],
)
def test_star_roundtrip_preserves_frame_and_metadata(tmp_path: Path, convention: str):
    shape, sampling = (9, 12, 15), np.array([1.5, 2.0, 3.0])
    centers = np.array([[1.25, 8.0, 4.5], [6.0, 2.5, 11.0]])
    relion = (centers - np.divide(shape, 2)) * sampling
    coordinates = centers if convention == "voxel" else relion
    angles = np.array([[20.0, 35.0, 70.0], [-10.0, 45.0, 5.0]])
    frame = Frame(shape, sampling, origin=(4.0, 5.0, 6.0))
    original = PoseTable.from_arrays(
        translations=coordinates,
        angles=angles,
        space=convention,
        columns={
            "_pytmeScore": np.array([0.75, np.nan]),
            "_rlnTomoName": np.array(["tomo_a", "tomo_b"]),
        },
        frame=frame,
        blocks={"data_optics": {"_rlnImagePixelSize": 2.0}},
    )
    source = str(tmp_path / "input.star")
    original.to_file(source)
    table = PoseTable.from_file(source)
    poses = table.to_voxels().poses
    np.testing.assert_allclose(poses.translation, centers)
    np.testing.assert_allclose(poses.rotation, euler_to_matrix(angles, seq="ZYZ"))

    output = str(tmp_path / "output.star")
    rewritten = table.to_voxels().replace(poses=poses)
    if convention == "centered_angstroms":
        rewritten = rewritten.to_centered_angstroms()
    rewritten.to_file(output)
    restored = PoseTable.from_file(output)
    assert restored.space == convention
    np.testing.assert_allclose(restored.translations, coordinates)
    np.testing.assert_allclose(restored.scores, [0.75, np.nan])
    np.testing.assert_array_equal(
        restored.columns["_rlnTomoName"], ["tomo_a", "tomo_b"]
    )
    assert restored.frame == frame
    assert restored.blocks == {"data_optics": {"_rlnImagePixelSize": ["2.0"]}}
    np.testing.assert_allclose(
        euler_to_matrix(restored.angles, seq="ZYZ"), poses.rotation, atol=1e-6
    )


def test_star_read_preserves_error(tmp_path: Path):
    path = tmp_path / "broken.star"
    path.write_text("data_particles\n\nloop_\n_rlnAngleRot\n0\n")
    args = SimpleNamespace(
        constraints=str(path),
        orientations_uncertainty=(2, 2, 2),
        coordinate_scale=1.0,
        orientations_offset=None,
    )
    with pytest.raises(ValueError):
        _constraint_seeds(args, Frame((16, 16, 16), 1.0))


def test_multi_tomogram_star_warns(caplog):
    import logging

    from tme.cli._common import pose_table_on
    from tme.io import Frame

    table = PoseTable.from_arrays(
        np.zeros((2, 3)),
        np.zeros((2, 3)),
        columns={"_rlnTomoName": np.array(["TS_01", "TS_02"])},
    )
    logger = logging.getLogger("tme.test")
    with caplog.at_level(logging.WARNING, logger="tme.test"):
        pose_table_on(table, Frame((8, 8, 8), 1.0), "picks.star", logger)
    assert len(caplog.records) == 1


@pytest.mark.parametrize("name", ["seeds.tbl", "seeds.txt"])
def test_unsupported_seed_format_rejected(tmp_path: Path, name):
    path = tmp_path / name
    path.write_text("0 0 0\n")
    args = SimpleNamespace(
        constraints=str(path),
        orientations_uncertainty=(2, 2, 2),
        coordinate_scale=1.0,
        orientations_offset=None,
    )
    with pytest.raises(ValueError):
        _constraint_seeds(args, Frame((16, 16, 16), 1.0))


@pytest.mark.parametrize("space", ["voxel", "centered_angstroms"])
def test_spacing_correction_preserves_voxel_indices(caplog, space):
    import logging

    from tme.cli._common import pose_table_on

    picks = PoseTable.from_arrays(
        [[4.0, 5.0, 6.0]], np.zeros((1, 3)), frame=Frame((8, 8, 8), 10.0)
    )
    if space == "centered_angstroms":
        picks = picks.to_centered_angstroms()
    logger = logging.getLogger("tme.test")
    with caplog.at_level(logging.WARNING, logger="tme.test"):
        moved = pose_table_on(picks, Frame((8, 8, 8), 1.0), "picks.star", logger)
    np.testing.assert_array_equal(moved.translations, [[4.0, 5.0, 6.0]])
    assert moved.frame == Frame((8, 8, 8), 1.0)
    assert len(caplog.records) == 1


@pytest.mark.parametrize("space", ["voxel", "centered_angstroms"])
@pytest.mark.parametrize(
    "target, expected",
    [
        (Frame((20, 24, 22), 2.0, (18, 8, 10)), [[6, 10, 12]]),
        (Frame((13, 12, 11), 4.0, (6, 8, 10)), [[6, 5, 6]]),
        (Frame((26, 24, 22), (4, 2, 4), (14, 4, 6)), [[4, 12, 7]]),
    ],
    ids=["cropped", "binned", "shifted-and-resampled"],
)
def test_framed_star_preserves_physical_positions(space, target, expected):
    import logging

    from tme.cli._common import pose_table_on

    source = Frame((26, 24, 22), 2.0, (6, 8, 10))
    picks = PoseTable.from_arrays([[12, 10, 12]], [[0, 0, 0]], frame=source)
    if space == "centered_angstroms":
        picks = picks.to_centered_angstroms()

    moved = pose_table_on(picks, target, "picks.star", logging.getLogger("tme.test"))

    np.testing.assert_array_equal(moved.translations, expected)
    assert moved.frame == target


@pytest.mark.parametrize(
    "frame, scale, warnings", [(True, 2.0, 1), (True, 1.0, 0), (False, 2.0, 0)]
)
def test_coordinate_scale_on_a_framed_star_warns(caplog, frame, scale, warnings):
    import logging

    from tme.cli._common import pose_table_on
    from tme.io import Frame

    target = Frame((8, 8, 8), 1.0)
    picks = PoseTable.from_arrays(
        [[4.0, 5.0, 6.0]], np.zeros((1, 3)), frame=target if frame else None
    )
    logger = logging.getLogger("tme.test")
    with caplog.at_level(logging.WARNING, logger="tme.test"):
        pose_table_on(picks, target, "picks.star", logger, scale)
    assert len(caplog.records) == warnings


def test_mesh_rejects_anisotropic_target(tmp_path: Path):
    mesh = tmp_path / "surface.obj"
    mesh.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    args = SimpleNamespace(
        constraints=str(mesh),
        orientations_uncertainty=(2, 2, 2),
        coordinate_scale=1.0,
        orientations_offset=None,
    )
    with pytest.raises(SystemExit):
        _constraint_seeds(args, Frame((16, 16, 16), (10.0, 10.0, 20.0)))


def test_mesh_seeds_turn_the_template_axis_onto_each_normal(tmp_path, monkeypatch):
    from tme.utils import normal_field

    normals = np.array([[0.0, 0.6, 0.8], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
    monkeypatch.setattr(
        normal_field,
        "compute_normal_field",
        lambda **kw: (np.full((3, 3), 8.0), normals),
    )
    mesh = tmp_path / "surface.obj"
    mesh.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    args = SimpleNamespace(
        constraints=str(mesh),
        orientations_uncertainty=(2, 2, 2),
        coordinate_scale=1.0,
        orientations_offset=None,
        mesh_mode="outward",
        trust_vertex_normals=False,
    )

    _, rotations, _, _ = _constraint_seeds(args, Frame((16, 16, 16), 1.0))
    turned = np.swapaxes(rotations, 1, 2) @ np.array([0.0, 0.0, 1.0])
    np.testing.assert_allclose(turned, normals, atol=1e-6)
