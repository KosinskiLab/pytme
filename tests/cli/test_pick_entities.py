"""
Tests for the merge of several inputs in ``pytme pick``.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pytest

from tme._testing.fixtures import match_result
from tme.cli import pick
from tme.cli.pick import _Merged
from tme.io.serialize import serialize

SHAPE = (6, 7, 8)
WHOLE = tuple(slice(0, n) for n in SHAPE)


def _read(foregrounds, backgrounds=()):
    with ExitStack() as stack:
        merged = _Merged.open(stack, foregrounds, backgrounds)
        merged.statistics(SHAPE, 0)
        return merged, merged.read(WHOLE)


def _foreground(path, scores, **metadata):
    data = match_result(
        np.asarray(scores, np.float32),
        np.zeros(SHAPE, np.int32),
        np.eye(3, dtype=np.float32)[None],
        **metadata,
    )
    serialize(data=data, filename=str(path))
    return path


def test_merge_preserves_voxel_entities(tmp_path):
    rng = np.random.default_rng(1)
    first = rng.uniform(0.1, 1.0, size=SHAPE).astype(np.float32)
    second = rng.uniform(0.1, 1.0, size=SHAPE).astype(np.float32)
    paths = (
        str(_foreground(tmp_path / "a.hdf5", first)),
        str(_foreground(tmp_path / "b.hdf5", second)),
    )

    _, (_, _, entities) = _read(paths)

    want = (second > first).astype(np.int8)
    assert want.any() and not want.all()
    np.testing.assert_array_equal(entities, want)


@pytest.mark.parametrize("background", [False, True])
@pytest.mark.parametrize(
    "metadata,label",
    [({"target_origin": (1.0, 0.0, 0.0)}, "origin"), ({"spacing": 2.0}, "spacing")],
)
def test_merge_rejects_mismatched_score_grid(tmp_path, background, metadata, label):
    scores = np.ones(SHAPE)
    reference = str(_foreground(tmp_path / "reference.hdf5", scores))
    mismatched = str(_foreground(tmp_path / "other.hdf5", scores, **metadata))
    with pytest.raises(ValueError, match=rf"other\.hdf5 has score grid {label}"):
        if background:
            _read((reference,), (mismatched,))
        else:
            _read((reference, mismatched))


def test_entity_volume_supports_128_inputs():
    results = [
        match_result(
            np.full((1, 1, 1), i, np.float32),
            np.zeros((1, 1, 1), np.int32),
            np.eye(3, dtype=np.float32)[None],
        )
        for i in range(128)
    ]
    scores, _, entities = _Merged(results).read((slice(0, 1),) * 3)
    assert scores.item() == 127
    assert entities.item() == 127


@pytest.mark.parametrize("count", [128, 129])
def test_pick_checks_the_combined_input_count(tmp_path: Path, count: int):
    path = tmp_path / "result.hdf5"
    path.touch()
    argv = ["-i", *([str(path)] * (count - 1)), "-i", str(path), "--n-peaks", "1"]
    if count > 128:
        with pytest.raises(SystemExit) as error:
            pick.parse_args(argv)
        assert error.value.code == 2
    else:
        assert len(pick.parse_args(argv).input_file) == 128


@pytest.mark.parametrize("reverse", [False, True])
def test_merge_remaps_rotations_to_shared_table(tmp_path: Path, reverse: bool):
    identity = np.eye(3, dtype=np.float32)
    turn_z = np.diag([-1.0, -1.0, 1.0]).astype(np.float32)
    turn_x = np.diag([1.0, -1.0, -1.0]).astype(np.float32)
    tables = (np.stack([identity, turn_z]), np.stack([turn_z, turn_x, identity]))
    paths = []
    for i, table in enumerate(tables):
        scores = np.full(SHAPE, 2.0 if i == 0 else 1.0, np.float32)
        index = np.full(SHAPE, 1 if i == 0 else 0, np.int32)
        if i == 1:
            scores[3:] = 3.0
            index[3:] = 1
        scores[0] = -np.inf
        index[0] = -1
        path = tmp_path / f"{i}.hdf5"
        serialize(str(path), match_result(scores, index, table))
        paths.append(str(path))

    data, (scores, index, _) = _read(paths[::-1] if reverse else paths)

    assert len(data.rotations) == 3
    np.testing.assert_array_equal(index[0], -1)
    assert np.isneginf(scores[0]).all()
    reached = np.isfinite(scores)
    expected = np.broadcast_to(turn_z, (*SHAPE, 3, 3)).copy()
    expected[3:] = turn_x
    np.testing.assert_array_equal(data.rotations[index[reached]], expected[reached])


def test_merge_takes_maximum_of_negative_scores(tmp_path):
    rng = np.random.default_rng(3)
    first = rng.uniform(-1.0, -0.1, size=SHAPE).astype(np.float32)
    second = rng.uniform(-1.0, -0.1, size=SHAPE).astype(np.float32)
    paths = (
        str(_foreground(tmp_path / "a.hdf5", first)),
        str(_foreground(tmp_path / "b.hdf5", second)),
    )

    _, (scores, _, entities) = _read(paths)

    np.testing.assert_array_equal(scores, np.maximum(first, second))
    np.testing.assert_array_equal(entities, (second > first).astype(np.int8))


def test_background_merge_takes_maximum_of_negative_scores(tmp_path):
    rng = np.random.default_rng(4)
    foreground = rng.uniform(0.1, 1.0, size=SHAPE).astype(np.float32)
    first = rng.uniform(-1.0, -0.1, size=SHAPE).astype(np.float32)
    second = rng.uniform(-1.0, -0.1, size=SHAPE).astype(np.float32)
    path = str(_foreground(tmp_path / "fg.hdf5", foreground))
    backgrounds = (
        str(_foreground(tmp_path / "a.hdf5", first)),
        str(_foreground(tmp_path / "b.hdf5", second)),
    )

    _, (scores, _, _) = _read((path,), backgrounds)

    background = np.maximum(first, second)
    want = foreground - background + background.mean()
    np.testing.assert_allclose(scores, want, atol=1e-6)


def test_unreached_background_preserves_foreground(tmp_path):
    rng = np.random.default_rng(5)
    foreground = rng.uniform(0.1, 1.0, size=SHAPE).astype(np.float32)
    background = rng.uniform(0.1, 1.0, size=SHAPE).astype(np.float32)
    background[:2] = -np.inf
    path = str(_foreground(tmp_path / "fg.hdf5", foreground))
    bg_path = str(_foreground(tmp_path / "bg.hdf5", background))

    _, (scores, _, _) = _read((path,), (bg_path,))

    reached = np.isfinite(background)
    want = np.where(
        reached, foreground - background + background[reached].mean(), foreground
    )
    assert np.isfinite(scores).all()
    np.testing.assert_allclose(scores, want, atol=1e-6)


def test_background_mean_does_not_depend_on_blocks(tmp_path):
    rng = np.random.default_rng(6)
    background = rng.uniform(-1.0, 1.0, size=SHAPE).astype(np.float32)
    background[:, :3] = -np.inf
    paths = (
        str(_foreground(tmp_path / "fg.hdf5", rng.uniform(size=SHAPE))),
        str(_foreground(tmp_path / "bg.hdf5", background)),
    )
    with ExitStack() as stack:
        merged = _Merged.open(stack, paths[:1], paths[1:])
        merged.statistics((2, 3, 3), 0)
        blocks = merged.mean
        merged.statistics(SHAPE, 0)
        assert blocks == pytest.approx(merged.mean, rel=1e-6)
        assert merged.mean == pytest.approx(background[np.isfinite(background)].mean())
