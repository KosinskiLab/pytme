"""
Tests for ``PoseTable`` and its file formats.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import numpy as np
import pytest

from tme.core.types import Poses
from tme.io import Frame, PoseTable
from tme.io.star import read_star
from tme.rotations import euler_to_matrix

# Chosen so no angle is a multiple of another and none is near a gimbal lock
ANGLES = np.array(
    [
        [37.0, 64.0, -128.0],
        [-95.5, 21.25, 173.0],
        [12.0, 141.0, 88.5],
        [160.0, 99.0, -47.0],
    ],
    dtype=np.float32,
)
TRANSLATIONS = np.array(
    [[25, 25, 25], [15, 30, 35], [35, 20, 15], [5, 45, 10]], dtype=np.float32
)

FRAME = Frame((8, 9, 10), 2.0, (13.0, 7.0, 5.0))
OPTICS = {"data_optics": {"_rlnImagePixelSize": [2.0]}}


def make_pose_table(**kwargs) -> PoseTable:
    columns = {
        "_pytmeScore": np.array([0.9, 0.8, 0.7, 0.6], np.float32),
        "_rlnClassNumber": np.array([1, 2, 3, 4]),
    }
    columns.update(kwargs.pop("columns", {}))
    return PoseTable.from_arrays(
        translations=TRANSLATIONS.copy(),
        angles=ANGLES.copy(),
        columns=columns,
        **kwargs,
    )


def test_integer_poses_converted_to_float():
    table = PoseTable.from_arrays(
        translations=TRANSLATIONS.astype(int), angles=ANGLES.astype(int)
    )
    assert np.issubdtype(table.translations.dtype, np.floating)
    assert np.issubdtype(table.angles.dtype, np.floating)


def test_initialization_error():
    with pytest.raises(ValueError):
        PoseTable.from_arrays(TRANSLATIONS, np.random.rand(5, 3))

    with pytest.raises(ValueError):
        PoseTable.from_arrays(translations=TRANSLATIONS[:, 0], angles=ANGLES)

    with pytest.raises(ValueError):
        PoseTable.from_arrays(TRANSLATIONS, ANGLES, blocks="not a dict")

    with pytest.raises(ValueError):
        PoseTable.from_arrays(TRANSLATIONS, ANGLES, columns="nope")


@pytest.mark.parametrize("positional", [False, True])
def test_poses_geometry_and_properties(positional):
    poses = Poses(euler_to_matrix(ANGLES).astype(np.float64), TRANSLATIONS.copy())
    table = PoseTable(poses) if positional else PoseTable(poses=poses)

    assert table.poses is poses
    assert table.translations is poses.translation
    np.testing.assert_allclose(table.angles, ANGLES, atol=1e-5)


def test_constructor_metadata_is_keyword_only():
    poses = Poses(euler_to_matrix(ANGLES), TRANSLATIONS)
    with pytest.raises(TypeError):
        PoseTable(poses, {})


def test_from_arrays_euler_conversion_and_metadata():
    scores = np.arange(len(TRANSLATIONS), dtype=np.float32)
    table = PoseTable.from_arrays(
        TRANSLATIONS.tolist(),
        ANGLES.tolist(),
        columns={"_pytmeScore": scores},
        frame=FRAME,
        blocks=OPTICS,
        space="centered_angstroms",
    )

    np.testing.assert_array_equal(table.translations, TRANSLATIONS)
    np.testing.assert_allclose(table.poses.rotation, euler_to_matrix(ANGLES))
    assert table.translations.dtype == np.float32
    assert table.poses.rotation.dtype == np.float32
    np.testing.assert_array_equal(table.scores, scores)
    assert table.frame == FRAME
    assert table.blocks == OPTICS
    assert table.space == "centered_angstroms"


def test_from_arrays_supports_empty_tables():
    table = PoseTable.from_arrays(np.empty((0, 3)), np.empty((0, 3)))

    assert table.translations.shape == (0, 3)
    assert table.poses.rotation.shape == (0, 3, 3)


@pytest.mark.parametrize(
    "translations, angles",
    [
        (TRANSLATIONS[:1], ANGLES),
        (TRANSLATIONS[:, 0], ANGLES),
        (TRANSLATIONS, ANGLES[:, 0]),
    ],
)
def test_from_arrays_rejects_invalid_geometry(translations, angles):
    with pytest.raises(ValueError):
        PoseTable.from_arrays(translations, angles)


@pytest.mark.parametrize(
    "geometry",
    [
        {"translations": TRANSLATIONS},
        {"angles": ANGLES},
        {"translations": TRANSLATIONS, "angles": ANGLES},
    ],
)
def test_constructor_and_replace_reject_euler_geometry(geometry):
    poses = Poses(euler_to_matrix(ANGLES), TRANSLATIONS)
    with pytest.raises(TypeError):
        PoseTable(poses=poses, **geometry)
    with pytest.raises((TypeError, ValueError)):
        make_pose_table().replace(poses=poses, **geometry)


@pytest.mark.parametrize(
    "geometry",
    [
        {},
        {"translations": TRANSLATIONS},
        {"angles": ANGLES},
        {"translations": TRANSLATIONS, "angles": ANGLES},
    ],
)
def test_constructor_requires_poses(geometry):
    with pytest.raises(TypeError):
        PoseTable(**geometry)


@pytest.mark.parametrize(
    "poses",
    [
        Poses(euler_to_matrix(ANGLES)),
        Poses(euler_to_matrix(ANGLES), TRANSLATIONS[:1]),
        Poses(np.eye(3), TRANSLATIONS[0]),
        Poses(np.eye(2)[None], np.zeros((1, 2))),
        "not poses",
    ],
)
def test_constructor_validates_supplied_poses(poses):
    with pytest.raises(ValueError):
        PoseTable(poses=poses)


def test_pose_replace_and_slice_preserve_columns():
    original = make_pose_table(blocks=OPTICS, frame=FRAME)
    poses = Poses(euler_to_matrix(ANGLES[::-1]), TRANSLATIONS + 0.25)
    updated = original.replace(poses=poses)
    subset = updated[[2, 0]]

    assert updated.poses is poses
    np.testing.assert_array_equal(subset.poses.rotation, poses.rotation[[2, 0]])
    np.testing.assert_array_equal(subset.translations, poses.translation[[2, 0]])
    np.testing.assert_array_equal(subset.scores, original.scores[[2, 0]])
    np.testing.assert_array_equal(original.translations, TRANSLATIONS)
    assert subset.blocks == original.blocks
    assert subset.frame == original.frame
    updated.columns["marker"] = np.ones(4)
    assert "marker" not in original.columns


def test_translation_updates_preserve_rotations():
    original = make_pose_table()
    shifted = original.replace(translations=TRANSLATIONS + 0.25)
    frame = Frame((51, 60, 71), [2.0, 3.0, 4.0])
    centered = shifted.to_centered_angstroms(frame)
    restored = centered.to_voxels(frame)

    for table in (shifted, centered, restored):
        np.testing.assert_array_equal(table.poses.rotation, original.poses.rotation)
    np.testing.assert_allclose(restored.translations, shifted.translations)


def test_jax_poses_slice_copy_and_write(tmp_path):
    import jax.numpy as jnp

    poses = Poses(jnp.asarray(euler_to_matrix(ANGLES)), jnp.asarray(TRANSLATIONS))
    original = PoseTable(poses=poses)
    assert original.poses is poses
    subset = original[[2, 0]].copy()
    path = tmp_path / "jax.star"
    subset.to_file(path)
    restored = PoseTable.from_file(path)

    np.testing.assert_allclose(
        restored.poses.rotation, np.asarray(poses.rotation)[[2, 0]], atol=1e-6
    )
    np.testing.assert_array_equal(restored.translations, TRANSLATIONS[[2, 0]])


def test_empty_poses_star_roundtrip(tmp_path):
    original = PoseTable(
        poses=Poses(np.empty((0, 3, 3), np.float32), np.empty((0, 3), np.float32))
    )
    assert original.angles.shape == (0, 3)
    assert original.copy().poses.rotation.shape == (0, 3, 3)
    path = tmp_path / "empty.star"
    original.to_file(path)
    restored = PoseTable.from_file(path)
    assert restored.poses.rotation.shape == (0, 3, 3)


def test_scores_default_when_not_provided():
    table = PoseTable.from_arrays(translations=TRANSLATIONS, angles=ANGLES)
    assert table.scores.shape == (4,)
    assert table.scores.dtype == np.float32
    assert np.all(table.scores == 0)


def test_class_number_defaults_one():
    table = PoseTable.from_arrays(translations=TRANSLATIONS, angles=ANGLES)
    assert np.all(table.columns["_rlnClassNumber"] == 1)


def test_scores_read_from_columns():
    payload = np.arange(4, dtype=np.float32)
    table = PoseTable.from_arrays(
        translations=TRANSLATIONS, angles=ANGLES, columns={"_pytmeScore": payload}
    )
    assert np.array_equal(table.scores, payload)


def test_explicit_class_number_preserved():
    payload = np.arange(4)
    table = PoseTable.from_arrays(
        translations=TRANSLATIONS,
        angles=ANGLES,
        columns={"_rlnClassNumber": payload},
    )
    assert np.array_equal(table.columns["_rlnClassNumber"], payload)


def test_star_roundtrip_preserves_pose_data(tmp_path):
    path = str(tmp_path / "out.star")
    matrices = euler_to_matrix(ANGLES)
    table = make_pose_table(
        columns={"_rlnDefocusU": np.full(4, 20000.0)},
        blocks={"data_optics": {"_rlnImagePixelSize": 2.62, "_rlnVoltage": 300.0}},
    )
    table.to_file(path)
    back = PoseTable.from_file(path)

    assert np.allclose(back.translations, table.translations)
    assert np.allclose(back.angles, table.angles, atol=1e-3)
    assert np.allclose(euler_to_matrix(back.angles), matrices, atol=1e-4)
    assert np.allclose(back.scores, table.scores)
    assert np.allclose(back.columns["_rlnDefocusU"], 20000.0)
    assert back.blocks == {
        "data_optics": {"_rlnImagePixelSize": ["2.62"], "_rlnVoltage": ["300.0"]}
    }


def test_star_roundtrip_integer_columns_and_padded_names(tmp_path):
    path = tmp_path / "in.star"
    path.write_text(
        "data_particles\n\nloop_\n"
        "_rlnCoordinateX\n_rlnCoordinateY\n_rlnCoordinateZ\n"
        "_rlnOpticsGroup\n_rlnTomoName\n_rlnDefocusU\n"
        "1\t2\t3\t1\t001\t20000.5\n4\t5\t6\t2\t002\t20001.5\n"
    )
    PoseTable.from_file(str(path)).to_file(str(tmp_path / "out.star"))
    particles = read_star(tmp_path / "out.star")["data_particles"]

    assert particles["_rlnOpticsGroup"] == ["1", "2"]
    assert particles["_rlnTomoName"] == ["001", "002"]
    assert particles["_rlnDefocusU"] == ["20000.5", "20001.5"]


def test_file_stores_angles_in_degrees(tmp_path):
    path = tmp_path / "out.star"
    PoseTable.from_arrays(
        translations=np.zeros((1, 3)), angles=np.array([[120.0, 45.0, -30.0]])
    ).to_file(str(path))

    text = path.read_text()
    assert "120.0" in text
    assert "2.0943" not in text
    assert "0.7853" not in text


def test_relion5_round_trip(tmp_path):
    path = str(tmp_path / "out.star")
    table = make_pose_table().to_centered_angstroms(Frame((50, 50, 50), 2.0))
    table.to_file(path, source_path="tomo.mrc")
    back = PoseTable.from_file(path)

    assert back.space == "centered_angstroms"
    assert np.allclose(back.translations, table.translations)
    assert np.allclose(back.angles, table.angles, atol=1e-3)

    rewritten = str(tmp_path / "rewritten.star")
    back.to_file(rewritten)
    assert "_rlnCenteredCoordinateXAngst" in (tmp_path / "rewritten.star").read_text()
    assert PoseTable.from_file(rewritten).space == "centered_angstroms"


def test_star_source_path_with_spaces_round_trips(tmp_path):
    path = str(tmp_path / "out.star")
    table = make_pose_table()
    table.columns["_pytmeScore"] = np.arange(
        table.translations.shape[0], dtype=np.float32
    )
    table.to_file(path, source_path="/data/my tomo 01.mrc")
    back = PoseTable.from_file(path)

    assert (
        list(back.columns["_rlnMicrographName"])
        == ["/data/my tomo 01.mrc"] * table.translations.shape[0]
    )
    assert np.allclose(back.columns["_pytmeScore"], table.columns["_pytmeScore"])
    assert np.allclose(back.translations, table.translations)


def test_duplicate_star_coordinates_warn_and_use_voxels(tmp_path):
    path = tmp_path / "both.star"
    path.write_text(
        "data_particles\n\nloop_\n"
        "_rlnCoordinateX\n_rlnCoordinateY\n_rlnCoordinateZ\n"
        "_rlnCenteredCoordinateXAngst\n_rlnCenteredCoordinateYAngst\n"
        "_rlnCenteredCoordinateZAngst\n1\t2\t3\t10\t20\t30\n"
    )
    with pytest.warns(UserWarning):
        loaded = PoseTable.from_file(str(path))
    assert loaded.space == "voxel"
    np.testing.assert_array_equal(loaded.translations, [[1, 2, 3]])
    assert not any(key.startswith("_rlnCenteredCoordinate") for key in loaded.columns)
    out = tmp_path / "rewritten.star"
    loaded.to_file(str(out))
    assert "_rlnCenteredCoordinateXAngst" not in out.read_text()


def test_coordinate_conversion_preserves_metadata():
    original = make_pose_table(
        frame=Frame((50, 60, 70), [2.0, 3.0, 4.0]), blocks=OPTICS
    )
    centered = original.to_centered_angstroms()
    assert centered.space == "centered_angstroms"
    np.testing.assert_allclose(
        centered.translations, (TRANSLATIONS - [25, 30, 35]) * [2.0, 3.0, 4.0]
    )
    restored = centered.to_voxels()
    assert restored.space == "voxel"
    np.testing.assert_allclose(restored.translations, original.translations)
    assert restored.frame == centered.frame == original.frame
    assert restored.blocks == original.blocks
    np.testing.assert_array_equal(restored.scores, original.scores)
    assert centered[[0, 2]].space == "centered_angstroms"
    assert centered.copy().space == "centered_angstroms"
    assert (
        centered.replace(translations=centered.translations).space
        == "centered_angstroms"
    )


def test_tbl_extension_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        make_pose_table().to_file(str(tmp_path / "out.tbl"))

    with pytest.raises(ValueError):
        PoseTable.from_file(str(tmp_path / "out.tbl"))


def test_getitem_subsets_columns():
    table = make_pose_table(columns={"_rlnDefocusU": np.arange(4.0)})
    subset = table[[0, 2]]

    assert len(subset) == 2
    assert np.array_equal(subset.translations, TRANSLATIONS[[0, 2]])
    np.testing.assert_allclose(subset.angles, ANGLES[[0, 2]], atol=1e-5)
    assert np.array_equal(subset.columns["_rlnDefocusU"], [0.0, 2.0])


@pytest.mark.parametrize(
    "key, expected",
    [
        (slice(1, 3), [1, 2]),
        (slice(None, None, -2), [3, 1]),
        (2, [2]),
        (-1, [3]),
        (range(0, 4, 3), [0, 3]),
        (np.array([False, True, False, True]), [1, 3]),
        ([], []),
    ],
)
def test_getitem_accepts_numpy_index_forms(key, expected):
    table = make_pose_table(columns={"_rlnDefocusU": np.arange(4.0)})
    subset = table[key]

    assert len(subset) == len(expected)
    assert subset.translations.shape == (len(expected), 3)
    assert np.array_equal(subset.translations, TRANSLATIONS[expected])
    np.testing.assert_allclose(subset.angles, ANGLES[expected], atol=1e-5)
    assert np.array_equal(subset.columns["_rlnDefocusU"], np.float64(expected))


@pytest.mark.parametrize("value", [np.array(300.0), np.arange(3.0)])
def test_column_length_matches_poses(value):
    with pytest.raises(ValueError):
        make_pose_table(columns={"_rlnVoltage": value})


@pytest.mark.parametrize("key", [4, -5, np.ones(3, dtype=bool)])
def test_getitem_rejects_out_of_range(key):
    with pytest.raises(IndexError):
        make_pose_table()[key]


def test_replace_copies_columns():
    o = make_pose_table()
    other = o.replace(translations=o.translations.copy())
    assert other.columns is not o.columns
    other.columns["marker"] = True
    assert "marker" not in o.columns


def test_replace_copies_blocks():
    o = make_pose_table(blocks=OPTICS)
    other = o.replace(translations=o.translations.copy())
    other.blocks["data_optics"]["_rlnImagePixelSize"].append(100.0)
    assert o.blocks == OPTICS


def test_copy_is_independent():
    table = make_pose_table()
    clone = table.copy()
    clone.translations[0] = -1
    assert not np.array_equal(clone.translations, table.translations)


def test_blocks_and_frame_preserved_by_getitem_and_copy():
    table = make_pose_table(blocks=OPTICS, frame=FRAME)
    for table in (table[np.arange(2)], table.copy()):
        assert table.blocks == OPTICS
        assert table.frame == FRAME


def test_to_star_blocks_precede_particles(tmp_path):
    path = tmp_path / "out.star"
    make_pose_table(blocks=OPTICS).to_file(str(path))

    text = path.read_text()
    assert "data_optics" in text
    assert "_rlnImagePixelSize" in text
    assert "2.0" in text
    assert text.index("data_optics") < text.index("data_particles")


def test_frame_block_roundtrip():
    assert Frame.from_block(FRAME.to_block()) == FRAME


def test_frame_roundtrip_after_particles(tmp_path):
    path = tmp_path / "out.star"
    make_pose_table(frame=FRAME).to_file(str(path))

    text = path.read_text()
    assert text.index("data_particles") < text.index("data_pytme")
    back = PoseTable.from_file(str(path))
    assert back.frame == FRAME
    assert back.blocks == {}


def test_to_star_particles_only(tmp_path):
    path = tmp_path / "out.star"
    make_pose_table().to_file(str(path))
    assert [x for x in path.read_text().splitlines() if x.startswith("data_")] == [
        "data_particles"
    ]
    back = PoseTable.from_file(str(path))
    assert back.frame is None
    assert back.blocks == {}


@pytest.mark.parametrize("name", ["data_particles", "data_pytme", "optics"])
def test_blocks_refuse_reserved_or_unprefixed_names(name):
    with pytest.raises(ValueError):
        make_pose_table(blocks={name: {"_rlnVoltage": 300.0}})


def test_anonymous_block_beside_particles_is_kept(tmp_path):
    path = tmp_path / "out.star"
    blocks = {"data_": {"_rlnTomoName": ["tomo1"]}}
    make_pose_table(blocks=blocks).to_file(str(path))
    assert PoseTable.from_file(str(path)).blocks == blocks


def test_frame_written_as_key_value_block(tmp_path):
    path = tmp_path / "out.star"
    make_pose_table(frame=FRAME).to_file(str(path))
    lines = path.read_text().splitlines()
    after = lines[lines.index("data_pytme") + 1 :]
    assert "loop_" not in after
    assert PoseTable.from_file(str(path)).frame == FRAME


def test_read_preserves_extra_blocks(tmp_path):
    path = tmp_path / "relion.star"
    blocks = {
        "data_general": {"_rlnTomoSubTomosAre2DStacks": ["1"]},
        "data_optics": {"_rlnOpticsGroup": ["1"]},
        "data_subtomograms": {"_rlnImageName": ["a.mrc"]},
    }
    make_pose_table(blocks=blocks, frame=FRAME).to_file(str(path))

    back = PoseTable.from_file(str(path))
    assert back.blocks == blocks
    assert back.frame == FRAME


def test_coordinate_conversion_requires_frame():
    with pytest.raises(ValueError):
        make_pose_table().to_centered_angstroms()


def test_to_star_reserved_columns_not_duplicated(tmp_path):
    path = tmp_path / "out.star"
    make_pose_table(columns={"_rlnDefocusU": np.full(4, 20000.0)}).to_file(str(path))

    header_lines = [
        line.strip()
        for line in path.read_text().split("\n")
        if line.startswith("_rln") or line.startswith("_pytme")
    ]
    assert header_lines.count("_pytmeScore") == 1
    assert header_lines.count("_rlnClassNumber") == 1
    assert "_rlnDefocusU" in header_lines


def test_from_star_requires_a_known_space(tmp_path):
    path = tmp_path / "out.star"
    path.write_text("data_particles\n\nloop_\n_rlnAngleRot\n0.0\n")
    with pytest.raises(ValueError):
        PoseTable.from_file(str(path))


def _star_fixture():
    import numpy as np

    from tme.io import PoseTable

    return PoseTable.from_arrays(
        translations=np.arange(6, dtype=np.float32).reshape(2, 3),
        angles=np.arange(6, dtype=np.float32).reshape(2, 3) * 10,
        columns={
            "_pytmeScore": np.asarray([0.5, 0.25], np.float32),
            "_rlnClassNumber": np.asarray([0, 0]),
            "_pytmeRefineShift": np.asarray([0.1, 0.2], np.float32),
        },
        blocks={"data_optics": {"_rlnOpticsGroup": 1, "_rlnImagePixelSize": 4.5}},
    )


@pytest.mark.parametrize("convention", ["voxel", "centered_angstroms"])
def test_star_output_matches_the_golden(tmp_path, convention):
    out = tmp_path / "pinned.star"
    fixture = _star_fixture()
    fixture = fixture.replace(space=convention)
    fixture.to_file(str(out), source_path="tomo.mrc")
    lines = out.read_text().splitlines()

    header_start = lines.index("data_particles") + 3
    columns = [x for x in lines[header_start:] if x.startswith("_")]
    coords = (
        [
            "_rlnCenteredCoordinateXAngst",
            "_rlnCenteredCoordinateYAngst",
            "_rlnCenteredCoordinateZAngst",
        ]
        if convention == "centered_angstroms"
        else ["_rlnCoordinateX", "_rlnCoordinateY", "_rlnCoordinateZ"]
    )
    identifier = (
        "_rlnTomoName" if convention == "centered_angstroms" else "_rlnMicrographName"
    )
    assert columns == [
        *coords,
        "_rlnAngleRot",
        "_rlnAngleTilt",
        "_rlnAnglePsi",
        identifier,
        "_pytmeScore",
        "_rlnClassNumber",
        "_pytmeRefineShift",
    ]

    rows = [x for x in lines[header_start:] if not x.startswith("_") and x.strip()]
    assert len(rows) == 2
    values = rows[0].split("\t")
    np.testing.assert_allclose(
        np.asarray(values[:6], float), [0, 1, 2, 0, 10, 20], atol=1e-5
    )
    assert values[6:] == ["tomo.mrc", "0.5", "0", "0.1"]


def test_tsv_is_rejected(tmp_path):
    path = tmp_path / "out.tsv"
    path.write_text(
        "x\ty\tz\teuler_x\teuler_y\teuler_z\tscore\tdetail\n"
        "1\t2\t3\t0\t0\t0\t0.5\t-1\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        _star_fixture().to_file(str(path))

    with pytest.raises(ValueError):
        PoseTable.from_file(str(path))


def test_empty_star_roundtrip(tmp_path):
    empty = PoseTable.from_arrays(
        translations=np.zeros((0, 3)), angles=np.zeros((0, 3))
    )
    empty.to_file(str(tmp_path / "empty.star"))
    assert len(PoseTable.from_file(str(tmp_path / "empty.star"))) == 0


def _relion_star(path, coordinates, extra):
    names = list(coordinates) + list(extra)
    rows = zip(*(list(coordinates.values()) + list(extra.values())))
    lines = ["data_particles", "loop_", *names, *(" ".join(map(str, r)) for r in rows)]
    path.write_text("\n".join(lines) + "\n")
    return str(path)


_CENTERED = {f"_rlnCenteredCoordinate{x}Angst": [10.0] for x in "XYZ"}
_SHIFTS = {f"_rlnOrigin{x}Angst": [s] for x, s in zip("XYZ", (1.0, 2.0, 3.0))}


def test_relion5_subtracts_coordinate_shifts(tmp_path):
    path = _relion_star(tmp_path / "p.star", _CENTERED, _SHIFTS)
    read = PoseTable.from_file(path)
    np.testing.assert_allclose(read.translations, [[9.0, 8.0, 7.0]])
    assert not set(_SHIFTS) & set(read.columns)


def test_relion4_preserves_unapplied_shifts(tmp_path):
    coordinates = {f"_rlnCoordinate{x}": [10.0] for x in "XYZ"}
    path = _relion_star(tmp_path / "p.star", coordinates, _SHIFTS)
    with pytest.warns(UserWarning):
        read = PoseTable.from_file(path)
    np.testing.assert_allclose(read.translations, [[10.0, 10.0, 10.0]])
    assert set(_SHIFTS) <= set(read.columns)


def test_subtomogram_orientations_rejected(tmp_path):
    subtomogram = {f"_rlnTomoSubtomogram{x}": [5.0] for x in ("Rot", "Tilt", "Psi")}
    path = _relion_star(tmp_path / "p.star", _CENTERED, subtomogram)
    with pytest.raises(ValueError):
        PoseTable.from_file(path)


def test_optics_groups_roundtrip(tmp_path):
    groups = make_pose_table(
        blocks={"data_optics": {"_rlnOpticsGroup": [1, 2], "_rlnVoltage": 300.0}}
    )
    groups.to_file(str(tmp_path / "groups.star"))
    optics = PoseTable.from_file(str(tmp_path / "groups.star")).blocks["data_optics"]
    assert optics == {"_rlnOpticsGroup": ["1", "2"], "_rlnVoltage": ["300.0", "300.0"]}


def test_relion5_odd_axis_center():
    voxel = PoseTable.from_arrays(
        translations=[[2.0, 3.0, 4.0]], angles=np.zeros((1, 3))
    )
    centred = voxel.to_centered_angstroms(Frame((5, 6, 7), 2.0))
    np.testing.assert_allclose(centred.translations, [[-1.0, 0.0, 1.0]])


@pytest.mark.parametrize("origin", [(0, 0, 0), (6, -12, 18)])
def test_voxel_conversion_preserves_physical_positions(origin):
    coarse = Frame((32, 32, 32), 12.0, origin)
    fine = Frame((64, 64, 64), 6.0)
    picks = make_pose_table(frame=coarse)

    moved = picks.to_voxels(fine)
    np.testing.assert_allclose(
        moved.translations, TRANSLATIONS * 2 + np.divide(origin, 6)
    )
    assert moved.frame == fine
    np.testing.assert_allclose(moved.to_voxels(coarse).translations, TRANSLATIONS)


def test_rescale_keeps_physical_voxel_positions():
    own = Frame((20, 24, 22), 2.0, (6, 8, 10))
    target = Frame((13, 12, 11), (4.0, 2.0, 1.0), (10, 4, 6))
    picks = PoseTable.from_arrays([[12, 10, 12]], [[0, 0, 0]], frame=own)

    moved = picks.rescale(target)
    np.testing.assert_allclose(moved.translations, [[5, 12, 28]])
    assert moved.frame == target

    centered = picks.to_centered_angstroms()
    np.testing.assert_array_equal(
        centered.rescale(target).translations, centered.translations
    )


def test_centered_angstroms_decode_on_the_recorded_grid():
    own = Frame((20, 24, 22), 2.0, (6, 8, 10))
    target = Frame((13, 12, 11), (4.0, 2.0, 1.0), (10, 4, 6))
    centered = PoseTable.from_arrays(
        [[12, 10, 12]], [[0, 0, 0]], frame=own
    ).to_centered_angstroms()

    np.testing.assert_allclose(centered.to_voxels(target).translations, [[5, 12, 28]])
    unframed = centered.replace(frame=None).to_voxels(target)
    np.testing.assert_allclose(unframed.translations, [[7.5, 4, 7.5]])


@pytest.mark.parametrize("space", ["voxel", "centered_angstroms"])
def test_centered_conversion_preserves_physical_positions_on_crop(space):
    source = Frame((17, 12, 12), 2.0, (6, 0, 0))
    crop = Frame((11, 12, 12), 2.0, (18, 0, 0))
    picks = PoseTable.from_arrays([[12, 4, 4]], [[0, 0, 0]], frame=source)
    if space == "centered_angstroms":
        picks = picks.to_centered_angstroms()

    centered = picks.to_centered_angstroms(crop)

    assert centered.frame == crop
    np.testing.assert_allclose(centered.translations, [[1, -4, -4]])
    np.testing.assert_allclose(centered.to_voxels().translations, [[6, 4, 4]])


def test_frameless_voxels_preserve_coordinates():
    frame = Frame((64, 64, 64), 6.0)
    placed = make_pose_table().to_voxels(frame)
    np.testing.assert_array_equal(placed.translations, TRANSLATIONS)
    assert placed.frame == frame


def test_coordinate_conversion_records_explicit_frame():
    frame = Frame((50, 60, 70), [2.0, 3.0, 4.0])
    centered = make_pose_table().to_centered_angstroms(frame)
    assert centered.frame == frame
    assert centered.to_voxels().frame == frame
