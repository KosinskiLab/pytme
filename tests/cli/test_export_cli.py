"""
Tests for ``pytme utils export``.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from collections import namedtuple

import numpy as np
import pytest

from tme._testing.fixtures import match_result
from tme.io import Density
from tme.io.serialize import serialize
from tme.rotations import euler_to_matrix

ORIGIN = (13.0, 7.0, 5.0)
SPACING = 4.5
SHAPE = (6, 7, 8)
ANGLES = ((0.0, 0.0, 0.0), (30.0, 45.0, 60.0), (10.0, 20.0, 30.0))


def _result(tmp_path, name="tomo2.hdf5"):
    rng = np.random.default_rng(0)
    scores = rng.random(SHAPE).astype(np.float32)
    scores[0, 0, 0] = np.nan
    scores[0, 0, 1] = -np.inf

    index = rng.integers(0, len(ANGLES), size=SHAPE).astype(np.int32)
    index[0, 0, 0] = -1
    rotations = np.stack([euler_to_matrix(angle) for angle in ANGLES])

    data = match_result(
        scores,
        index,
        rotations,
        target_origin=ORIGIN,
        spacing=SPACING,
        target_path="tomo2.mrc",
        template_path="ribosome.mrc",
    )
    path = tmp_path / name
    serialize(data=data, filename=str(path))
    return path, data


def _read_csv(path):
    rows = path.read_text().strip().splitlines()
    header = rows[0].split(",")
    body = [[float(x) for x in row.split(",")] for row in rows[1:]]
    return header, body


@pytest.fixture(scope="module")
def exported(tmp_path_factory, pytme):
    tmp_path = tmp_path_factory.mktemp("export")
    path, data = _result(tmp_path)
    result = pytme("utils", "export", "-i", str(path), cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    return tmp_path, data, result


def test_score_volume_preserves_target_geometry(exported):
    tmp_path, data, _ = exported
    scores = Density.from_file(str(tmp_path / "tomo2_scores.mrc"))
    assert scores.origin == ORIGIN
    assert scores.spacing == pytest.approx((SPACING,) * len(SHAPE))

    searched = np.isfinite(data.scores)
    np.testing.assert_allclose(scores.data[searched], data.scores[searched])


def test_unsearched_voxels_are_written_as_zero(exported):
    tmp_path, data, _ = exported
    assert not np.isfinite(data.scores[0, 0, 0])
    assert not np.isfinite(data.scores[0, 0, 1])

    scores = Density.from_file(str(tmp_path / "tomo2_scores.mrc")).data
    assert np.isfinite(scores).all()
    assert scores[0, 0, 0] == 0.0
    assert scores[0, 0, 1] == 0.0


def test_angle_volume_stores_winning_rotation(exported):
    tmp_path, data, _ = exported

    angles = Density.from_file(str(tmp_path / "tomo2_angles.mrc"))
    np.testing.assert_array_equal(angles.data, data.rotation_index.astype(np.float32))
    assert angles.data[0, 0, 0] == -1
    assert angles.origin == ORIGIN


def test_angle_table_uses_zyz_degrees(exported):
    tmp_path, _, _ = exported

    header, body = _read_csv(tmp_path / "tomo2_angles.csv")
    assert header == ["index", "rot", "tilt", "psi"]
    assert [int(row[0]) for row in body] == list(range(len(ANGLES)))
    for row, angle in zip(body, ANGLES):
        np.testing.assert_allclose(
            euler_to_matrix(row[1:]), euler_to_matrix(angle), atol=1e-5
        )


def test_scores_only_leaves_out_the_angles(tmp_path, pytme):
    path, _ = _result(tmp_path)
    assert (
        pytme(
            "utils",
            "export",
            "-i",
            str(path),
            "--scores-only",
            cwd=tmp_path,
        ).returncode
        == 0
    )

    assert (tmp_path / "tomo2_scores.mrc").exists()
    assert not (tmp_path / "tomo2_angles.mrc").exists()
    assert not (tmp_path / "tomo2_angles.csv").exists()


def test_output_prefix_defaults_to_input(tmp_path, pytme):
    path, _ = _result(tmp_path, name="run7.hdf5")
    assert pytme("utils", "export", "-i", str(path), cwd=tmp_path).returncode == 0

    assert (tmp_path / "run7_scores.mrc").exists()
    assert not (tmp_path / "tomo2_scores.mrc").exists()
    assert not (tmp_path / "run7.mrc").exists()


def test_explicit_prefix_preserved(tmp_path, pytme):
    path, _ = _result(tmp_path)
    out = tmp_path / "sub" / "run7"
    assert (
        pytme(
            "utils",
            "export",
            "-i",
            str(path),
            "-o",
            str(out),
            cwd=tmp_path,
        ).returncode
        == 0
    )

    assert (tmp_path / "sub" / "run7_scores.mrc").exists()
    assert (tmp_path / "sub" / "run7_angles.mrc").exists()
    assert (tmp_path / "sub" / "run7_angles.csv").exists()


def test_peak_list_rejected(tmp_path, pytme):
    peak_type = namedtuple("Result", ("score", "position", "index", "metadata"))
    meta_type = namedtuple("Result", ("target_origin", "spacing", "arguments"))
    peaks = peak_type(
        score=np.zeros(5, dtype=np.float32),
        position=np.zeros((5, 3), dtype=np.int32),
        index=np.zeros(5, dtype=np.int32),
        metadata=meta_type(np.asarray(ORIGIN), np.full(3, SPACING), None),
    )
    path = tmp_path / "peaks.hdf5"
    serialize(data=peaks, filename=str(path))

    result = pytme("utils", "export", "-i", str(path), cwd=tmp_path)
    assert result.returncode != 0
    assert not list(tmp_path.glob("peaks_*"))


def test_a_2d_result_is_refused(tmp_path, pytme):
    rotations = np.stack([np.eye(2), np.eye(2)]).astype(np.float32)
    data = match_result(
        np.zeros((6, 7), np.float32),
        np.zeros((6, 7), np.int32),
        rotations,
        target_origin=(0.0, 0.0),
        spacing=(1.0, 1.0),
        target_path="plane.mrc",
        template_path="t.mrc",
    )
    path = tmp_path / "plane.hdf5"
    serialize(str(path), data)

    result = pytme("utils", "export", "--input", str(path), cwd=tmp_path)
    assert result.returncode != 0
    assert not list(tmp_path.glob("plane_*"))
