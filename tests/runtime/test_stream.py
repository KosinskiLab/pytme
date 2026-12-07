"""
Tests for streaming run results into sinks.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import os
from functools import cache, partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tme._testing.fixtures import named_score, with_padding
from tme.core.geometry import Geometry
from tme.core.reducer import (
    MaxState,
    max_filter_peaks,
    max_over_rotations,
    max_over_translations,
)
from tme.core.reducer.aggregation import _Mean
from tme.runtime.match import run
from tme.runtime.plan import plan_target
from tme.runtime.sink import memmap_sink, ram_sink

TARGET, TEMPLATE = (99, 80, 65), (12, 10, 8)
SPLIT_BUDGET = 8 << 20
OFFSET = (43, 26, 28)
ORDER = 1


@cache
def _plan(pad_target: bool):
    plan = plan_target(
        TARGET, TEMPLATE, budget=SPLIT_BUDGET, pad_target=True, ms=named_score("FLC")
    )
    return with_padding(plan, pad_target)


@cache
def _data():
    rng = np.random.default_rng(5)
    template = rng.normal(size=TEMPLATE).astype(np.float32)
    target = rng.normal(size=TARGET).astype(np.float32) * 0.1
    target[tuple(slice(o, o + t) for o, t in zip(OFFSET, TEMPLATE))] += 5.0 * template
    return target, template


@cache
def _rotations():
    rotation = np.stack([np.eye(3), np.roll(np.eye(3), 1, axis=0)]).astype(np.float32)
    return jnp.asarray(rotation)


def _bare(geom):
    return max_over_rotations(geom)._replace(result=None)


def _run(pad_target: bool, out=None, reducer=_bare):
    target, template = _data()
    return run(
        target,
        jnp.asarray(template),
        jnp.ones(TEMPLATE, jnp.float32),
        _rotations(),
        _plan(pad_target),
        ms=named_score("CC"),
        reducer=reducer,
        interp_order=ORDER,
        out=out,
    )


@cache
def _folded(pad_target: bool):
    captured = []

    def factory(geom):
        base = _bare(geom)

        def absorb(state, box, origin):
            captured.append((jax.tree.map(np.asarray, box), tuple(origin)))
            return base.absorb(state, box, origin)

        return base._replace(absorb=absorb)

    return captured, _run(pad_target, reducer=factory)


def _reducer(pad_target: bool):
    return _bare(
        Geometry.build(
            _plan(pad_target).chunks[0].shape, TEMPLATE, pad_target=pad_target
        )
    )


def _stream(pad_target: bool, alloc=None, absorb=None) -> MaxState:
    """Fold the captured boxes into a sink, stopping short of ``Reducer.result``."""
    reducer = _reducer(pad_target)
    absorb = reducer.absorb if absorb is None else absorb

    state = None
    for box, origin in _folded(pad_target)[0]:
        if state is None:
            state = reducer.allocate(box, TARGET, alloc or memmap_sink)
        state = absorb(state, box, origin)
    return state


def _covering(plan, voxel):
    return [
        box
        for box in plan.chunks
        if all(s <= v < s + n for v, s, n in zip(voxel, box.start, box.shape))
    ]


def _spy(alloc):
    calls = []

    def wrapped(name, shape, dtype, fill):
        calls.append((name, tuple(shape)))
        return alloc(name, shape, dtype, fill)

    return wrapped, calls


def _relative(got, want) -> float:
    return float(np.abs(np.asarray(got) - np.asarray(want)).max() / np.abs(want).max())


@pytest.mark.parametrize("pad_target", [True, False])
def test_fixture_particle_crosses_seam(pad_target):
    plan = _plan(pad_target)
    want = _folded(pad_target)[1]
    peak = np.unravel_index(int(np.argmax(want.score)), want.score.shape)

    assert len(_covering(plan, peak)) > 1
    assert len(plan.chunks) > len(plan.buckets) > 0


@pytest.mark.parametrize("pad_target", [True, False])
def test_memmap_sink_matches_ram(pad_target):
    want = _folded(pad_target)[1]
    got = _stream(pad_target)

    assert isinstance(got.score, np.memmap)
    assert not isinstance(want.score, np.memmap)
    assert np.array_equal(np.asarray(got.score), want.score)
    assert np.array_equal(np.asarray(got.index), want.index)
    assert got.square.value == want.square.value


# Padded chunks agree where they overlap, so only unpadded ones show an overwrite.
@pytest.mark.parametrize("pad_target", [False])
def test_overlap_overwrite_differs_from_merge(pad_target):
    def clobber(state: MaxState, box: MaxState, origin) -> MaxState:
        region = tuple(slice(s, s + n) for s, n in zip(origin, box.score.shape))
        state.score[region] = np.asarray(box.score)
        state.index[region] = np.asarray(box.index)
        return MaxState(
            score=state.score,
            index=state.index,
            square=state.square + box.square,
            null=state.null,
        )

    want = _folded(pad_target)[1]
    got = _stream(pad_target, absorb=clobber)

    assert not np.array_equal(np.asarray(got.score), want.score)
    assert not np.array_equal(np.asarray(got.index), want.index)
    # The scalars are summed either way, so a suite comparing only those would pass.
    assert got.square.value == want.square.value


def test_unreached_voxels_keep_empty_value():
    reducer = max_over_rotations(Geometry.build((8, 8), (3, 3)))
    box = MaxState(
        score=np.zeros((4, 4), np.float32),
        index=np.zeros((4, 4), np.int32),
        square=_Mean(total=np.zeros(()), count=np.zeros(())),
        null=_Mean(total=np.zeros(()), count=np.zeros(())),
    )
    state = reducer.absorb(reducer.allocate(box, (8, 8), memmap_sink), box, (0, 0))

    assert np.all(np.isneginf(np.asarray(state.score)[4:]))
    assert np.all(np.asarray(state.index)[4:] == -1)
    assert np.all(np.asarray(state.score)[:4, :4] == 0.0)


def test_memmap_ties_match_ram():
    reducer = max_over_rotations(Geometry.build((8, 8), (3, 3)))
    boxes = [
        (
            MaxState(
                score=np.ones((4, 4), np.float32),
                index=np.full((4, 4), rotation_index, np.int32),
                square=_Mean(total=np.zeros(()), count=np.zeros(())),
                null=_Mean(total=np.zeros(()), count=np.zeros(())),
            ),
            origin,
        )
        for rotation_index, origin in ((7, (0, 0)), (3, (2, 2)))
    ]

    states = []
    for alloc in (ram_sink, memmap_sink):
        state = reducer.allocate(boxes[0][0], (8, 8), alloc)
        for box, origin in boxes:
            state = reducer.absorb(state, box, origin)
        states.append(state)

    assert np.array_equal(np.asarray(states[0].index), np.asarray(states[1].index))


def test_memmap_run_matches_ram():
    want = _run(True, out=None)
    got = _run(True, out=memmap_sink)

    assert isinstance(got.score, np.memmap)
    assert isinstance(got.index, np.memmap)
    assert _relative(got.score, want.score) < 1e-4
    assert abs(got.square.value / want.square.value - 1.0) < 1e-4

    peak = np.unravel_index(int(np.argmax(want.score)), want.score.shape)
    assert int(got.index[peak]) == int(want.index[peak])


def test_multi_bucket_streams_into_single_output():
    plan = plan_target(
        TARGET,
        TEMPLATE,
        budget=8 << 30,
        regions=[
            (slice(0, 99), slice(0, 40), slice(0, 65)),
            (slice(0, 32), slice(40, 80), slice(0, 65)),
            (slice(32, 99), slice(40, 80), slice(0, 65)),
        ],
        pad_target=True,
        ms=named_score("FLC"),
    )
    assert len(plan.buckets) == len(plan.chunks) > 1

    target, template = _data()
    args = dict(ms=named_score("CC"), interp_order=ORDER, reducer=_bare, plan=plan)
    common = (jnp.asarray(template), jnp.ones(TEMPLATE, jnp.float32), _rotations())
    got = run(target, *common, out=memmap_sink, **args)
    want = run(target, *common, **args)

    assert isinstance(got.score, np.memmap)
    assert _relative(got.score, want.score) < 1e-4


# Three shapes, since a uniform plan cannot tell one divisor from one per box.
UNEQUAL_BOXES = (
    (slice(0, 99), slice(0, 40), slice(0, 65)),
    (slice(0, 32), slice(40, 80), slice(0, 65)),
    (slice(32, 99), slice(40, 80), slice(0, 65)),
)

# What the planner produces on its own and the 0.3.4 goldens were taken on.
EQUAL_BOXES = (
    (slice(0, 50), slice(0, 80), slice(0, 65)),
    (slice(49, 99), slice(0, 80), slice(0, 65)),
)


def _explicit(boxes):
    return plan_target(
        TARGET,
        TEMPLATE,
        budget=8 << 30,
        regions=list(boxes),
        pad_target=True,
        ms=named_score("FLC"),
    )


def _stored(boxes) -> float:
    """The stored mean squared score used by ``--n-false-positives``."""
    target, template = _data()
    out = run(
        target,
        jnp.asarray(template),
        jnp.ones(TEMPLATE, jnp.float32),
        _rotations(),
        _explicit(boxes),
        ms=named_score("CC"),
        reducer=max_over_rotations,
        interp_order=ORDER,
    )
    return float(out.mean_square)


def _mean_square(boxes) -> float:
    """Through ``max_over_translations``, so the divisor cancels and only pooling is checked."""
    plan = _explicit(boxes)
    assert len(plan.buckets) == 1

    target, template = _data()
    n_rotations = int(_rotations().shape[0])
    state = run(
        target,
        jnp.asarray(template),
        jnp.ones(TEMPLATE, jnp.float32),
        _rotations(),
        plan,
        ms=named_score("CC"),
        reducer=partial(max_over_translations, n_rotations=n_rotations),
        interp_order=ORDER,
    )
    return float(state.mean_square)


def test_mixed_box_shapes_match_unsplit_mean_square():
    plan = _explicit(UNEQUAL_BOXES)
    assert len(plan.buckets) == len(plan.chunks) == len(UNEQUAL_BOXES)

    got = _stored(UNEQUAL_BOXES)
    want = _stored((tuple(slice(0, n) for n in TARGET),))
    per_box = float(np.mean([_mean_square((box,)) for box in UNEQUAL_BOXES]))
    assert abs(got / want - 1.0) < 1e-4
    assert abs(got / per_box - 1.0) > 1e-3


def test_equal_boxes_match_pooled_mean_square():
    plan = _explicit(EQUAL_BOXES)
    assert len(plan.buckets) == 1 and len(plan.chunks) == len(EQUAL_BOXES)

    got = _stored(EQUAL_BOXES)
    pooled = _mean_square(EQUAL_BOXES)
    per_box = float(np.mean([_mean_square((box,)) for box in EQUAL_BOXES]))

    assert abs(got / pooled - 1.0) < 1e-4
    assert abs(got / per_box - 1.0) < 1e-4


def test_only_sink_allocates_target_shape():
    alloc, calls = _spy(memmap_sink)
    got = _run(True, out=alloc)

    assert len(_plan(True).chunks) > 2
    assert [shape for _, shape in calls] == [TARGET, TARGET]
    assert _relative(got.score, _run(True).score) < 1e-4


def test_result_uses_sink_file():
    got = _run(True, out=memmap_sink)

    scores = np.memmap(got.score.filename, dtype=got.score.dtype, mode="r")
    assert np.array_equal(scores.reshape(TARGET), np.asarray(got.score))
    assert os.stat(got.index.filename).st_size == got.index.nbytes


def test_nonspatial_reducer_ignores_sink():
    alloc, calls = _spy(memmap_sink)
    factory = partial(max_filter_peaks, k=4, min_distance=5)
    got = _run(True, out=alloc, reducer=factory)

    assert calls == []
    assert not isinstance(got.score, np.memmap)
    assert np.asarray(got.position).shape == (4, 3)


def test_hdf5_dataset_sink(tmp_path):
    h5py = pytest.importorskip("h5py")

    with h5py.File(tmp_path / "run.h5", "w") as handle:

        def sink(group):
            def alloc(name, shape, dtype, fill):
                data = handle.create_dataset(
                    f"{group}/{name}",
                    shape=tuple(shape),
                    dtype=dtype,
                    chunks=True,
                    compression="lzf",
                )
                data[...] = fill
                return data

            return alloc

        got = _stream(True, alloc=sink("folded"))
        assert handle["folded/scores"].compression == "lzf"
        assert handle["folded/scores"].chunks is not None
        assert np.array_equal(np.asarray(got.score), _folded(True)[1].score)

        # Through the driver too, since a non-array sink is what jax cannot hold.
        assert _relative(_run(True, out=sink("run")).score, _run(True).score) < 1e-4


def test_sink_allocation_initialized():
    data = ram_sink("scores", (4, 4), np.float32, -np.inf)
    assert type(data) is np.ndarray
    assert np.all(np.isneginf(data))

    data = memmap_sink("scores", (4, 4), np.float32, -np.inf)
    assert isinstance(data, np.memmap)
    assert np.all(np.isneginf(data))
    assert os.path.exists(data.filename)


@pytest.mark.parametrize("use_buffer", [False, True], ids=["slice", "buffer"])
def test_memmap_file_lifetime_matches_array(use_buffer):
    import gc

    out = memmap_sink("score", (4, 4), np.float32, -np.inf)
    path = out.filename
    view = memoryview(out.base) if use_buffer else out[1:]
    del out
    gc.collect()
    assert os.path.exists(path)

    del view
    gc.collect()
    assert not os.path.exists(path)


def test_memmap_sink_uses_tmpdir(tmp_path, monkeypatch):
    import tempfile
    from pathlib import Path

    monkeypatch.setenv("TMPDIR", str(tmp_path))
    # tempfile caches the directory it resolved first, so the change must be re-read.
    monkeypatch.setattr(tempfile, "tempdir", None)

    out = memmap_sink("score", (4, 4), np.float32, -np.inf)

    assert Path(out.filename).parent == tmp_path
    assert np.all(np.isneginf(out))
