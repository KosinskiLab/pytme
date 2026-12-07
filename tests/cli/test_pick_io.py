"""
Tests for the inputs and outputs of ``pytme pick``.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from argparse import Namespace
from collections import namedtuple
from contextlib import ExitStack
from pathlib import Path

import mrcfile
import numpy as np
import pytest

from tme._testing.fixtures import match_result
from tme.cli.pick import _Merged
from tme.io.serialize import serialize

ORIGIN = (13.0, 7.0, 5.0)
TARGET_SHAPE = (8, 9, 10)
SPACING = 4.5


def _rotations(n_poses):
    """Distinct matrices, so a table that loses its order shows it."""
    table = np.stack(
        [np.diag(np.roll([1.0, -1.0, -1.0], i)) for i in range(n_poses)]
    ).astype(np.float32)
    return table


def _run_output(shape=(8, 9, 10), n_poses=3, **metadata):
    rng = np.random.default_rng(0)
    scores = rng.random(shape).astype(np.float32)
    index = rng.integers(0, n_poses, size=shape).astype(np.int32)
    return match_result(scores, index, _rotations(n_poses), **metadata)


def test_stored_run_roundtrip(tmp_path):
    path = tmp_path / "result.h5"
    written = _run_output()
    serialize(str(path), written)

    with ExitStack() as stack:
        data = _Merged.open(stack, [str(path)])
        scores, index, _ = data.read(tuple(slice(0, n) for n in data.shape))

    np.testing.assert_allclose(scores, written.scores)
    np.testing.assert_array_equal(index, written.rotation_index)
    assert data.mean_square == pytest.approx(0.25)
    np.testing.assert_array_equal(data.rotations, _rotations(3))


def _match_data(
    tmp_path, origin=ORIGIN, shape=TARGET_SHAPE, spacing=SPACING, **metadata
):
    template = np.zeros((4, 4, 4), dtype=np.float32)
    template[1:3, 1:3, 1:3] = 1.0
    with mrcfile.new(str(tmp_path / "template.mrc"), overwrite=True) as handle:
        handle.set_data(template)
        handle.voxel_size = spacing

    data = _run_output(
        shape=shape,
        target_origin=origin,
        spacing=spacing,
        target_path=str(tmp_path / "target.mrc"),
        template_path=str(tmp_path / "template.mrc"),
        **metadata,
    )
    return data


def _build_match_output(tmp_path, scores=None, **metadata):
    data = _match_data(tmp_path, **metadata)
    if scores is not None:
        data = data._replace(scores=np.asarray(scores, np.float32))
    out = tmp_path / "source.hdf5"
    serialize(data=data, filename=str(out))
    return out


@pytest.fixture
def match_output(tmp_path):
    return _build_match_output(tmp_path)


@pytest.mark.parametrize(
    ("format", "column"),
    [("relion4", "_rlnMicrographName"), ("relion5", "_rlnTomoName")],
)
def test_pick_writes_each_winning_inputs_target(tmp_path, format, column, pytme):
    from tme.io import PoseTable

    data = _match_data(tmp_path)
    paths = []
    for name, position, score in (("left", (2, 2, 2), 0.9), ("right", (5, 6, 7), 0.4)):
        scores = np.full(TARGET_SHAPE, -np.inf, np.float32)
        scores[position] = score
        metadata = data.metadata._replace(
            target_path=str(tmp_path / f"{name}.mrc"),
        )
        path = tmp_path / f"{name}.hdf5"
        serialize(str(path), data._replace(scores=scores, metadata=metadata))
        paths.append(str(path))

    output = tmp_path / "pick.star"
    result = pytme(
        "pick",
        *[
            "-i",
            *paths,
            "-o",
            str(output),
            "--n-peaks",
            "2",
            "--output-format",
            format,
            "--edge-distance",
            "0",
            "--exclusion-radius",
            "1",
        ],
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr
    picks = PoseTable.from_file(str(output))
    assert picks.columns[column].tolist() == ["left.mrc", "right.mrc"]
    assert picks.columns["_rlnClassNumber"].tolist() == [1, 2]
    np.testing.assert_array_equal(
        picks.to_voxels().translations, [[2, 2, 2], [5, 6, 7]]
    )


@pytest.mark.parametrize("output_flag", ["--output", "-o", "--output-prefix", None])
def test_pick_records_the_target_in_the_star(
    tmp_path, match_output, output_flag, pytme
):
    from tme.io import PoseTable

    output = (
        tmp_path / "nested" / "picks.star"
        if output_flag
        else match_output.with_suffix(".star")
    )
    result = pytme(
        "pick",
        *[
            "--input",
            str(match_output),
            "--output-format",
            "relion4",
            "--n-peaks",
            "10",
            *([output_flag, str(output)] if output_flag else []),
        ],
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr
    assert output.is_file()
    assert not Path(str(output) + ".star").exists()

    table = PoseTable.from_file(str(output))
    assert table.blocks == {}
    assert table.frame.origin == (13.0, 7.0, 5.0)
    assert table.frame.shape == (8, 9, 10)


@pytest.mark.parametrize("target_available", [True, False])
def test_relion5_uses_the_matching_geometry(tmp_path, target_available, pytme):
    from tme.io import PoseTable

    shape = (32, 32, 32)
    center = (8, 10, 12)
    scores = np.zeros(shape, np.float32)
    scores[center] = 1.0
    source = _build_match_output(tmp_path, shape=shape, spacing=2.0, scores=scores)

    if target_available:
        with mrcfile.new(str(tmp_path / "target.mrc"), overwrite=True) as handle:
            handle.set_data(np.zeros(shape, dtype=np.float32))
            handle.voxel_size = 1.0

    result = pytme(
        "pick",
        *[
            "--input",
            str(source),
            "--output-format",
            "relion5",
            "--n-peaks",
            "1",
            "--output",
            str(tmp_path / "picks.star"),
        ],
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr

    path = str(tmp_path / "picks.star")
    table = PoseTable.from_file(path)
    assert table.blocks == {}
    assert table.frame.shape == shape
    assert table.frame.spacing == (2.0, 2.0, 2.0)
    np.testing.assert_allclose(table.translations, [[-16.0, -12.0, -8.0]])
    poses = table.to_voxels().poses
    np.testing.assert_allclose(poses.translation, [center])


def test_alignment_output_rejected(tmp_path, match_output, pytme):
    result = pytme(
        "pick",
        *[
            "--input",
            str(match_output),
            "--output-format",
            "alignment",
            "--output",
            str(tmp_path / "aligned"),
        ],
        cwd=tmp_path,
    )
    assert result.returncode != 0
    assert not list(tmp_path.glob("aligned_*"))


def _picked(pytme, tmp_path, match_output, extra):
    from tme.io import PoseTable

    result = pytme(
        "pick",
        *[
            "--input",
            str(match_output),
            "--output-format",
            "relion4",
            "--n-peaks",
            "10",
            "--output",
            str(tmp_path / "picks.star"),
            *extra,
        ],
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr
    return PoseTable.from_file(str(tmp_path / "picks.star"))


def test_peak_oversampling_subvoxel_positions(tmp_path, match_output, pytme):
    whole = _picked(pytme, tmp_path, match_output, [])
    refined = _picked(pytme, tmp_path, match_output, ["--peak-oversampling", "8"])

    grid, subvoxel = whole.translations, refined.translations
    assert np.array_equal(grid, np.rint(grid))
    assert not np.array_equal(subvoxel, np.rint(subvoxel))
    assert np.abs(subvoxel - grid).max() <= 0.75

    grid_scores = whole.columns["_pytmeScore"]
    refined_scores = refined.columns["_pytmeScore"]
    assert np.all(refined_scores >= grid_scores - 1e-6)
    assert np.any(refined_scores > grid_scores + 1e-4)


def test_unclaimed_scores_have_nonnegative_classes(tmp_path, pytme):
    from tme.io import PoseTable

    scores = -1.0 - np.random.default_rng(0).random(TARGET_SHAPE)
    source = _build_match_output(tmp_path, scores=scores)

    result = pytme(
        "pick",
        *[
            "--input",
            str(source),
            "--output-format",
            "relion4",
            "--n-peaks",
            "5",
            "--output",
            str(tmp_path / "picks.star"),
        ],
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr

    classes = PoseTable.from_file(str(tmp_path / "picks.star")).columns[
        "_rlnClassNumber"
    ]
    assert len(classes) > 0
    assert np.all(classes == 1)


def test_search_mask_preserves_unreached_voxels(
    tmp_path,
    pytme,
):
    mask = np.zeros(TARGET_SHAPE, dtype=np.float32)
    mask[:4] = 1
    with mrcfile.new(str(tmp_path / "mask.mrc")) as handle:
        handle.set_data(np.ascontiguousarray(mask.T))

    data = _match_data(tmp_path)
    scores = np.array(data.scores)
    scores[5:] = -np.inf
    serialize(str(tmp_path / "unreached.hdf5"), data._replace(scores=scores))
    excluded = np.where(mask > 0, scores, -np.inf).astype(np.float32)
    serialize(str(tmp_path / "excluded.hdf5"), data._replace(scores=excluded))

    masked, _ = _picks(
        pytme,
        tmp_path,
        tmp_path / "unreached.hdf5",
        "masked",
        ["--search-mask", str(tmp_path / "mask.mrc")],
    )
    expected, _ = _picks(pytme, tmp_path, tmp_path / "excluded.hdf5", "excluded")

    np.testing.assert_array_equal(masked.translations, expected.translations)


@pytest.mark.parametrize(
    "extra",
    [
        ["--search-mask", "small.mrc", "--n-peaks", "5"],
        ["--n-false-positives", "1", "--min-boundary-distance", "100"],
    ],
    ids=["mask-shape", "no-score-inside-border"],
)
def test_invalid_input_reports_error(tmp_path, match_output, extra, pytme):
    with mrcfile.new(str(tmp_path / "small.mrc")) as handle:
        handle.set_data(np.ones((4, 4, 4), np.float32))

    result = pytme(
        "pick",
        *["--input", str(match_output), "--output", str(tmp_path / "p.star"), *extra],
        cwd=tmp_path,
    )
    assert result.returncode == 1
    assert "Traceback" not in result.stderr


def test_result_2d_reports_error(tmp_path, pytme):
    rng = np.random.default_rng(0)
    data = match_result(
        rng.random((8, 9)).astype(np.float32),
        np.zeros((8, 9), np.int32),
        np.eye(2, dtype=np.float32)[None],
        target_origin=(0.0, 0.0),
        spacing=SPACING,
    )
    serialize(data=data, filename=str(tmp_path / "flat.hdf5"))

    result = pytme(
        "pick",
        *["--input", str(tmp_path / "flat.hdf5"), "--n-peaks", "5"],
        cwd=tmp_path,
    )
    assert result.returncode == 1
    assert "Traceback" not in result.stderr


def test_no_stats_is_rejected(tmp_path, match_output, pytme):
    result = pytme(
        "pick",
        *[
            "--input",
            str(match_output),
            "--n-peaks",
            "5",
            "--no-stats",
            "--output",
            str(tmp_path / "picks.star"),
        ],
        cwd=tmp_path,
    )
    assert result.returncode == 2, result.stderr
    assert not (tmp_path / "picks.star").exists()


def _non_volume(kind):
    if kind == "peaks":
        peaks = namedtuple("Result", ("score", "position", "index", "metadata"))
        return peaks(
            np.zeros(5, np.float32),
            np.zeros((5, 3), np.int32),
            np.zeros(5, np.int32),
            None,
        )
    pose_max = namedtuple("Result", ("score", "mean_square", "metadata"))
    return pose_max(np.zeros(5, np.float32), np.zeros(()), None)


@pytest.mark.parametrize("kind", ("peaks", "pose_max"))
def test_missing_score_volume_rejected(tmp_path, kind, pytme):
    source = tmp_path / "source.hdf5"
    serialize(data=_non_volume(kind), filename=str(source))

    result = pytme(
        "pick",
        *[
            "--input",
            str(source),
            "--n-peaks",
            "1",
            "--output",
            str(tmp_path / "picks.star"),
        ],
        cwd=tmp_path,
    )
    assert result.returncode == 1
    assert not (tmp_path / "picks.star").exists()


def test_pick_rejects_unversioned_metadata(tmp_path, pytme):
    data = _match_data(tmp_path)
    meta_type = namedtuple("Result", ("target_origin", "spacing", "arguments"))
    metadata = meta_type(
        data.metadata.target_origin,
        data.metadata.spacing,
        Namespace(
            target=data.metadata.target_path, template=data.metadata.template_path
        ),
    )
    source = tmp_path / "old.hdf5"
    serialize(str(source), data._replace(metadata=metadata))

    result = pytme("pick", *["--input", str(source), "--n-peaks", "1"], cwd=tmp_path)

    assert result.returncode == 1
    assert "Match metadata is missing 'schema_version'." in result.stderr


def test_false_positive_cutoff_uses_mean_square(tmp_path, pytme):
    from tme.io import PoseTable

    rng = np.random.default_rng(3)
    scores = rng.random(TARGET_SHAPE).astype(np.float32)
    # Peaks above the derived cutoff, spaced beyond --min-distance.
    for site in ((2, 2, 2), (5, 6, 7)):
        scores[site] = 40.0
    rotations = _rotations(3)

    # Far from scores.std(), so the two candidate statistics differ.
    mean_square = 100.0
    data = match_result(
        scores,
        np.zeros(TARGET_SHAPE, np.int32),
        rotations,
        mean_square=mean_square,
        target_path=str(tmp_path / "target.mrc"),
        template_path=str(tmp_path / "template.mrc"),
    )
    template = np.zeros((4, 4, 4), dtype=np.float32)
    template[1:3, 1:3, 1:3] = 1.0
    with mrcfile.new(str(tmp_path / "template.mrc"), overwrite=True) as handle:
        handle.set_data(template)
        handle.voxel_size = SPACING

    source = tmp_path / "source.hdf5"
    serialize(data=data, filename=str(source))

    result = pytme(
        "pick",
        *[
            "--input",
            str(source),
            "--n-false-positives",
            "1",
            "--output",
            str(tmp_path / "picks.star"),
        ],
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr

    picks = PoseTable.from_file(str(tmp_path / "picks.star")).translations
    assert sorted(map(tuple, np.rint(picks).astype(int).tolist())) == [
        (2, 2, 2),
        (5, 6, 7),
    ]


def test_false_positive_count_cannot_exceed_correlations(tmp_path, match_output, pytme):
    output = tmp_path / "picks.star"
    n_fp = 3 * np.prod(TARGET_SHAPE) + 1
    result = pytme(
        "pick",
        *[
            "--input",
            str(match_output),
            "--output",
            str(output),
            "--n-false-positives",
            str(n_fp),
        ],
        cwd=tmp_path,
    )

    assert result.returncode == 1
    assert not output.exists()


@pytest.mark.parametrize("mean_square", [-1.0, np.inf])
def test_false_positive_cutoff_rejects_invalid_mean_square(
    tmp_path, mean_square, pytme
):
    source = _build_match_output(tmp_path, mean_square=mean_square)
    output = tmp_path / "picks.star"
    result = pytme(
        "pick",
        *["--input", str(source), "--output", str(output), "--n-false-positives", "1"],
        cwd=tmp_path,
    )

    assert result.returncode == 1
    assert not output.exists()


@pytest.mark.parametrize(
    "argv",
    [
        pytest.param(["--peak-caller", "PeakCallerSort"], id="sort-caller"),
        pytest.param(["--peak-caller", "PeakCallerFast"], id="fast-caller"),
        pytest.param(["--peak-caller", "PeakCallerScipy"], id="scipy-caller"),
        pytest.param(["--peak-caller", "maximum_filter"], id="maximum_filter"),
        pytest.param(
            ["--peak-caller", "recursive_masking"],
            id="recursive_masking",
        ),
        pytest.param(["--peak-caller", "skimage"], id="skimage"),
        pytest.param(["--output-format", "hdf5"], id="hdf5"),
        pytest.param(["--output-format", "extraction"], id="extraction"),
        pytest.param(
            ["--extraction-box-size", "12"],
            id="extraction-box-size",
        ),
        pytest.param(["--use-memmap"], id="use-memmap"),
        pytest.param(
            ["--invert-target-contrast", "12"],
            id="invert-target-contrast",
        ),
        pytest.param(["--output-format", "orientations"], id="orientations"),
        pytest.param(["--snr"], id="snr"),
        pytest.param(["--orientations", "picks.star"], id="orientations-input"),
    ],
)
def test_legacy_feature_rejected(argv, tmp_path):
    from tme.cli.pick import parse_args

    (tmp_path / "input.hdf5").touch()
    with pytest.raises(SystemExit) as excinfo:
        parse_args(
            [
                "--input",
                str(tmp_path / "input.hdf5"),
                "--n-peaks",
                "1",
                "--output",
                str(tmp_path / "picks.star"),
                *argv,
            ]
        )
    assert excinfo.value.code == 2
    assert [p.name for p in tmp_path.iterdir()] == ["input.hdf5"]


@pytest.mark.parametrize("output", ["out/", "out.star"])
def test_output_directory_rejected(output, tmp_path):
    from tme.cli.pick import parse_args

    (tmp_path / "input.hdf5").touch()
    (tmp_path / "out.star").mkdir()
    with pytest.raises(SystemExit) as excinfo:
        parse_args(
            [
                "--input",
                str(tmp_path / "input.hdf5"),
                "--n-peaks",
                "1",
                "--output",
                str(tmp_path / output),
            ]
        )
    assert excinfo.value.code == 2


def _picks(pytme, tmp_path, source, name, extra=()):
    from tme.io import PoseTable

    argv = ["--input", str(source), "--output-format", "relion4"]
    argv += ["--n-peaks", "5", "--output", str(tmp_path / f"{name}.star"), *extra]
    result = pytme("pick", *argv, cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    return PoseTable.from_file(str(tmp_path / f"{name}.star")), result.stderr


@pytest.mark.parametrize("flag", ["--search-mask", "--target-mask", "-M"])
def test_search_mask_excludes_outside_negative_scores(tmp_path, flag, pytme):
    mask = np.zeros(TARGET_SHAPE, dtype=np.float32)
    mask[:4] = 1
    with mrcfile.new(str(tmp_path / "mask.mrc")) as handle:
        handle.set_data(np.ascontiguousarray(mask.T))

    data = _match_data(tmp_path)
    data.scores[:] -= 2.0
    serialize(str(tmp_path / "full.hdf5"), data)
    excluded = np.where(mask > 0, data.scores, -np.inf)
    serialize(str(tmp_path / "excluded.hdf5"), data._replace(scores=excluded))

    full, _ = _picks(pytme, tmp_path, tmp_path / "full.hdf5", "full")
    masked, _ = _picks(
        pytme,
        tmp_path,
        tmp_path / "full.hdf5",
        "masked",
        [flag, str(tmp_path / "mask.mrc")],
    )
    expected, _ = _picks(pytme, tmp_path, tmp_path / "excluded.hdf5", "excluded")

    np.testing.assert_array_equal(masked.translations, expected.translations)
    assert np.all(mask[tuple(masked.translations.astype(int).T)] > 0)
    assert np.all(masked.scores < 0)
    assert not np.array_equal(masked.translations, full.translations)


@pytest.mark.parametrize(
    ("scores", "shape", "crop_ratio"),
    [
        (TARGET_SHAPE, (13, 15, 16), (5, 3)),
        (TARGET_SHAPE, TARGET_SHAPE, (5, 3)),
        ((8, 9, 15), (11, 12, 21), (7, 5)),
    ],
)
def test_search_mask_of_a_cropped_match_may_be_on_either_grid(
    tmp_path, scores, shape, crop_ratio, pytme
):
    step = np.divide(shape, scores).max()
    mask = np.zeros(shape, dtype=np.float32)
    mask[: int(4 * step)] = 1
    with mrcfile.new(str(tmp_path / "mask.mrc")) as handle:
        handle.set_data(np.ascontiguousarray(mask.T))

    data = _match_data(
        tmp_path, shape=scores, source_shape=shape, crop_ratio=crop_ratio
    )
    source = tmp_path / "source.hdf5"
    serialize(str(source), data)
    excluded = np.array(data.scores)
    excluded[4:] = -np.inf
    serialize(str(tmp_path / "excluded.hdf5"), data._replace(scores=excluded))

    masked, _ = _picks(
        pytme, tmp_path, source, "masked", ["--search-mask", str(tmp_path / "mask.mrc")]
    )
    expected, _ = _picks(pytme, tmp_path, tmp_path / "excluded.hdf5", "excluded")

    assert len(expected.translations) > 0
    np.testing.assert_array_equal(masked.translations, expected.translations)


@pytest.mark.parametrize(
    ("shape", "crop_ratio"),
    [((13, 15, 16), (1, 1)), ((14, 15, 16), (5, 3)), ((16, 18, 20), (5, 3))],
)
def test_search_mask_on_another_grid_is_rejected(tmp_path, shape, crop_ratio, pytme):
    with mrcfile.new(str(tmp_path / "mask.mrc")) as handle:
        handle.set_data(np.ones(shape[::-1], np.float32))
    source_shape = (13, 15, 16) if crop_ratio == (5, 3) else TARGET_SHAPE
    source = _build_match_output(
        tmp_path, source_shape=source_shape, crop_ratio=crop_ratio
    )

    result = pytme(
        "pick",
        *["--input", str(source), "--output", str(tmp_path / "p.star")]
        + ["--n-peaks", "5", "--search-mask", str(tmp_path / "mask.mrc")],
        cwd=tmp_path,
    )
    assert result.returncode == 1
    assert f"has shape {shape}" in result.stderr


@pytest.mark.parametrize("masked_by", ["search_mask", "constrained_result"])
def test_masked_peak_oversampling_preserves_position(
    tmp_path: Path, masked_by: str, pytme
):
    source = tmp_path / "source.hdf5"
    data = _match_data(tmp_path, shape=(12, 12, 12))
    grid = np.indices(data.scores.shape)
    scores = np.exp(-sum((axis - 6.0) ** 2 for axis in grid) / 2).astype(np.float32)
    mask = np.zeros(scores.shape, np.float32)
    mask[6, 6, 6] = 1
    extra = []
    if masked_by == "constrained_result":
        scores[mask == 0] = -np.inf
    else:
        with mrcfile.new(str(tmp_path / "mask.mrc")) as handle:
            handle.set_data(np.ascontiguousarray(mask.T))
        extra = ["--search-mask", str(tmp_path / "mask.mrc")]
    serialize(str(source), data._replace(scores=scores))

    picks, stderr = _picks(
        pytme,
        tmp_path,
        source,
        "oversampled",
        ["--n-peaks", "1", "--peak-oversampling", "8", *extra],
    )

    np.testing.assert_array_equal(picks.translations, [[6.0, 6.0, 6.0]])
    assert "invalid value" not in stderr


@pytest.mark.parametrize("factor", ["0", "0.5"])
def test_pick_refuses_oversampling_below_one(factor, tmp_path):
    from tme.cli.pick import get_parser

    (tmp_path / "scores.hdf5").touch()
    with pytest.raises(SystemExit):
        get_parser().parse_args(
            ["-i", str(tmp_path / "scores.hdf5"), "--peak-oversampling", factor]
        )


@pytest.mark.parametrize("extra", [["--min-score", "1e9"], ["--max-score=-1e9"]])
def test_no_peaks_still_writes_a_star(tmp_path, match_output, extra, pytme):
    assert len(_picked(pytme, tmp_path, match_output, extra).translations) == 0


def test_missing_output_extension_defaults_to_star(tmp_path, match_output, pytme):
    result = pytme(
        "pick",
        *[
            "--input",
            str(match_output),
            "--n-peaks",
            "3",
            "-o",
            str(tmp_path / "picks"),
        ],
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "picks.star").exists()
