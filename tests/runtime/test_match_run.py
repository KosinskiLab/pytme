"""
Tests for the matching run over split targets.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import re
import warnings
from functools import cache, partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tme._testing.fixtures import (
    ArrayReader,
    blob_template,
    named_score,
    planted_target,
    random_rotations,
    with_padding,
)
from tme._testing.traces import count_traces
from tme.core.geometry import Geometry, target_padding
from tme.core.match import _matched, build
from tme.core.reducer import (
    Reducer,
    constrained,
    max_filter_peaks,
    max_over_rotations,
    max_over_translations,
    recursive_masking_peaks,
)
from tme.core.types import Poses
from tme.filters.apply import evaluate_filter
from tme.filters.compose import ComposableFilter, Compose
from tme.runtime.match import run
from tme.runtime.plan import plan_target

TARGET, TEMPLATE = (99, 80, 65), (12, 10, 8)

SPLIT_BUDGET = 8 << 20

ORDER, ROTATION_BATCH = 1, 1

LOCAL_SCORES = ["CC", "FLC", "FLCSphericalMask", "GCC", "Likelihood", "MCC"]


@cache
def _data():
    """White noise and not blobs, so no compared lag is a near cancellation."""
    rng = np.random.default_rng(3)
    return (
        rng.normal(size=TARGET).astype(np.float32),
        rng.normal(size=TEMPLATE).astype(np.float32),
    )


@cache
def _rotations():
    return random_rotations(3, 3, 0)


def _in_slice(box):
    return tuple(slice(s, s + n) for s, n in zip(box.start, box.shape))


def _mask():
    return jnp.ones(TEMPLATE, jnp.float32)


def _bare(geom):
    return max_over_rotations(geom)._replace(result=None)


@pytest.mark.parametrize(
    "rotations",
    [
        None,
        jnp.empty((0, 3, 3)),
        jnp.eye(3),
        jnp.zeros((2, 3, 2)),
        Poses(rotation=jnp.eye(3)[None], translation=jnp.zeros((1, 3))),
    ],
)
def test_run_rejects_empty_rotation_batch(rotations):
    target, template = _data()
    with pytest.raises(ValueError):
        run(target, template, None, rotations, ms=named_score("CC"))


def test_integer_template_matches_float32_template():
    from tme.rotations import euler_to_matrix

    rng = np.random.default_rng(9)
    target = rng.normal(size=(8, 8, 8)).astype(np.float32)
    template = rng.integers(0, 8, (4, 4, 4), dtype=np.int16)
    rotations = euler_to_matrix([[17.0, 5.0, 11.0]])
    ms = named_score("FLC")

    integer = run(target, template, None, rotations, ms=ms)
    float32 = run(target, template.astype(np.float32), None, rotations, ms=ms)

    np.testing.assert_array_equal(integer.scores, float32.scores)


def test_host_inputs_preserved_until_device_placement(monkeypatch):
    from tme.runtime import match as runtime

    captured = {}
    replicate = runtime.Replicated

    def capture(**arrays):
        captured.update(arrays)
        return replicate(**arrays)

    monkeypatch.setattr(runtime, "Replicated", capture)
    template = np.ones((3, 3), np.float32)
    mask = np.ones_like(template)
    run(
        np.ones((8, 8), np.float32),
        template,
        mask,
        np.eye(2, dtype=np.float32)[None],
        devices=(jax.devices()[0],),
        ms=named_score("CC"),
        interp_order=1,
    )
    assert captured["template"] is template
    assert captured["mask"] is mask


@pytest.mark.parametrize("operation", ["match", "refine"])
@pytest.mark.parametrize("shape", [(4, 4), (9, 8), (8, 8, 1)])
def test_run_rejects_a_mismatched_target_mask(operation: str, shape: tuple[int, ...]):
    from tme.runtime import refine

    runner = run if operation == "match" else refine.run
    kwargs = {} if operation == "match" else {"search_radius": 1}
    poses = Poses(rotation=np.eye(2)[None], translation=np.ones((1, 2)))
    with pytest.raises(ValueError):
        runner(
            np.ones((8, 8), np.float32),
            np.ones((3, 3), np.float32),
            None,
            poses.rotation if operation == "match" else poses,
            ms=named_score("MCC"),
            target_mask=np.ones(shape, np.float32),
            **kwargs,
        )


@pytest.mark.parametrize("split_target", [False, True])
def test_background_needs_a_background_plan(split_target):
    shape, box = (16, 14, 12), (5, 5, 5)
    regions = None
    if split_target:
        regions = [
            (slice(start, start + 8), slice(0, 14), slice(0, 12)) for start in (0, 8)
        ]
    plan = plan_target(
        shape,
        box,
        budget=1 << 30,
        regions=regions,
        max_workers=4,
        pad_target=True,
        ms=named_score("FLC"),
    )
    assert (len(plan.chunks) > 1) == split_target
    assert plan.schedule.n_inner > 1
    with pytest.raises(ValueError):
        run(
            np.zeros(shape, np.float32),
            np.ones(box, np.float32),
            None,
            random_rotations(4, 3, 8),
            plan,
            ms=named_score("FLC"),
            background=np.ones(box, np.float32),
        )


@pytest.mark.parametrize("split_target", [False, True])
def test_background_centered_over_whole_target(split_target):
    rng = np.random.default_rng(6)
    target = rng.normal(size=(16, 14, 12)).astype(np.float32)
    template = rng.normal(size=(5, 5, 5)).astype(np.float32)
    background = rng.normal(size=template.shape).astype(np.float32)
    rotations = random_rotations(4, 3, 8)
    regions = None
    if split_target:
        regions = [
            (slice(start, start + 8), slice(0, 14), slice(0, 12)) for start in (0, 8)
        ]
    plan = plan_target(
        target.shape,
        template.shape,
        budget=1 << 30,
        regions=regions,
        pad_target=True,
        background=True,
        ms=named_score("FLC"),
    )

    def match(array, **kwargs):
        return run(
            target, array, None, rotations, plan, ms=named_score("FLC"), **kwargs
        )

    foreground = match(template)
    null = match(background).scores
    corrected = match(template, background=background)
    expected = foreground.scores - (null - null.mean())
    np.testing.assert_allclose(corrected.scores, expected, atol=1e-6)
    np.testing.assert_array_equal(corrected.rotation_index, foreground.rotation_index)


@pytest.mark.parametrize("score", ["CC", "FLC"])
def test_thin_chunks_match_unsplit(score):
    rng = np.random.default_rng(3)
    target = rng.normal(size=(20, 14, 12)).astype(np.float32)
    template = rng.normal(size=(8, 8, 8)).astype(np.float32)
    background = rng.normal(size=template.shape).astype(np.float32)
    rotations = random_rotations(4, 3, 8)
    slabs = [(slice(s, s + 4), slice(0, 14), slice(0, 12)) for s in range(0, 20, 4)]

    def match(regions):
        plan = plan_target(
            target.shape,
            template.shape,
            budget=1 << 30,
            regions=regions,
            pad_target=True,
            background=True,
            ms=named_score("FLC"),
        )
        out = run(
            target,
            template,
            None,
            rotations,
            plan,
            ms=named_score(score),
            background=background,
        )
        return out, plan

    whole, _ = match(None)
    split, plan = match(slabs)
    assert sum(np.prod(chunk.shape) for chunk in plan.chunks) == target.size

    scale = np.abs(whole.scores).max()
    np.testing.assert_allclose(split.scores, whole.scores, rtol=0, atol=1e-5 * scale)
    assert split.mean_square == pytest.approx(whole.mean_square, rel=1e-5)


@cache
def _plan(pad_target: bool):
    plan = plan_target(
        TARGET, TEMPLATE, budget=SPLIT_BUDGET, pad_target=True, ms=named_score("FLC")
    )
    return with_padding(plan, pad_target)


def _padded(target, pad_target: bool, shape=TARGET):
    width = tuple(zip(*target_padding(TEMPLATE, pad_target)))
    return np.pad(np.asarray(target), width, mode="symmetric")


@cache
def _unsplit(name: str, pad_target: bool):
    target, template = _data()
    geom = Geometry.build(TARGET, TEMPLATE, pad_target=pad_target)
    fn = build(
        named_score(name),
        max_over_rotations(geom),
        geom,
        ORDER,
        rotation_batch=ROTATION_BATCH,
    )
    state = fn(
        jnp.asarray(_padded(target, pad_target)),
        jnp.asarray(template),
        _mask(),
        _rotations(),
        None,
    )
    return np.asarray(state.score), np.asarray(state.index)


def _split(name: str, pad_target: bool, plan=None, reader=None):
    target, template = _data()
    plan = _plan(pad_target) if plan is None else plan
    return run(
        target if reader is None else reader,
        jnp.asarray(template),
        _mask(),
        _rotations(),
        plan,
        ms=named_score(name),
        reducer=_bare,
        interp_order=ORDER,
    )


def test_unplanned_run_uses_single_chunk(monkeypatch):
    import tme.runtime.match as runtime

    plans = []

    def record(*args, **kwargs):
        plans.append(plan_target(*args, **kwargs))
        return plans[-1]

    monkeypatch.setattr(runtime, "plan_target", record)
    target, template = _data()
    got = run(
        target,
        jnp.asarray(template),
        _mask(),
        _rotations(),
        ms=named_score("CC"),
        reducer=_bare,
        interp_order=ORDER,
    )
    assert [len(plan.chunks) for plan in plans] == [1]
    assert plans[0].pad_target

    whole = plan_target(
        TARGET, TEMPLATE, budget=1 << 40, pad_target=True, ms=named_score("FLC")
    )
    want = _split("CC", True, plan=whole)
    assert _relative(np.asarray(got.score), np.asarray(want.score)).max() < 1e-5


def _partial(geom):
    """Low-face planes whose value is whatever the transform wraps onto them."""
    out = np.zeros(geom.target_shape, bool)
    for axis, n in enumerate(a - c for a, c in zip(geom.anchor, geom.crop_start)):
        index = [slice(None)] * out.ndim
        index[axis] = slice(0, max(n, 0))
        out[tuple(index)] = True
    return out


def _comparable(pad_target: bool, plan=None):
    """Voxels neither the reference nor any box computed from a partial overlap."""
    out = ~_partial(Geometry.build(TARGET, TEMPLATE, pad_target=pad_target))
    for box in (plan or _plan(pad_target)).chunks:
        geom = Geometry.build(box.shape, TEMPLATE, pad_target=pad_target)
        held = np.zeros(TARGET, bool)
        held[_in_slice(box)] = _partial(geom)
        out &= ~held
    return out


def _interior(shape=TARGET):
    low = tuple(t // 2 for t in TEMPLATE)
    high = tuple(t - 1 - l for t, l in zip(TEMPLATE, low))
    out = np.zeros(shape, bool)
    out[tuple(slice(l, m - h) for l, h, m in zip(low, high, shape))] = True
    return out


def _relative(got, want) -> np.ndarray:
    return np.abs(got - want) / np.abs(want).max()


@pytest.mark.parametrize("pad_target", [False, True])
def test_fixture_plan_splits_target(pad_target):
    plan = _plan(pad_target)
    assert len(plan.chunks) > 1
    assert all(box.shape != TARGET for box in plan.chunks)
    assert plan.pad_target is pad_target


def _seam_band(plan):
    """Voxels within a template of a face of some box, where a wrap can be read."""
    low = tuple(t // 2 for t in TEMPLATE)
    high = tuple(t - 1 - l for t, l in zip(TEMPLATE, low))

    out = np.zeros(TARGET, bool)
    for box in plan.chunks:
        held = np.zeros(TARGET, bool)
        held[_in_slice(box)] = True
        inner = np.zeros(TARGET, bool)
        inner[
            tuple(
                slice(s + l, s + n - h)
                for s, n, l, h in zip(box.start, box.shape, low, high)
            )
        ] = True
        out |= held & ~inner
    return out | ~_interior()


def test_unpadded_splits_have_seam_errors():
    want_score, _ = _unsplit("CC", False)
    got = _split("CC", False)
    deviation = _relative(got.score, want_score)

    band = _seam_band(_plan(False))
    assert 0.3 < (~band).mean() < 0.8, "the fixture has to have both kinds of voxel"
    assert deviation[~band].max() < 1e-5
    assert deviation[band].max() > 0.1


def test_splitting_pads_the_target():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        split = plan_target(
            TARGET,
            TEMPLATE,
            budget=SPLIT_BUDGET,
            pad_target=False,
            ms=named_score("FLC"),
        )
        whole = plan_target(
            TARGET, TEMPLATE, budget=1 << 30, pad_target=False, ms=named_score("FLC")
        )
    assert len(split.chunks) > 1 and split.pad_target is True
    assert len(whole.chunks) == 1 and whole.pad_target is False


def test_fixture_has_seam_crossing_signal():
    target, template = _data()
    box_shape = _plan(False).chunks[0].shape
    corner = tuple(slice(0, n) for n in box_shape)

    def _scored(data, shape):
        geom = Geometry.build(shape, TEMPLATE, pad_target=False)
        fn = build(
            named_score("CC"),
            max_over_rotations(geom),
            geom,
            ORDER,
            rotation_batch=ROTATION_BATCH,
        )
        state = fn(
            jnp.asarray(data), jnp.asarray(template), _mask(), _rotations(), None
        )
        return np.asarray(state.score)

    want = _scored(target, TARGET)[corner]
    got = _scored(target[corner], box_shape)
    deviation = np.abs(got - want) / np.abs(want).max()

    keep = _interior(box_shape)
    assert deviation[keep].max() < 1e-5
    assert deviation[~keep].max() > 0.1


@pytest.mark.parametrize("name", LOCAL_SCORES)
def test_split_matches_unsplit_local_scores(name):
    want_score, want_index = _unsplit(name, True)
    got = _split(name, True)
    keep = _comparable(True)
    assert got.score.shape == TARGET
    assert np.all(np.isfinite(got.score)), "every voxel has to have been produced"
    assert keep.mean() > 0.85, "only the partial-overlap planes may be excluded"
    assert _relative(got.score[keep], want_score[keep]).max() < 1e-5
    # A near tie may go to either rotation.
    assert (got.index[keep] != want_index[keep]).mean() < 1e-4


def test_padded_split_matches_all_voxels():
    assert any(t % 2 == 0 for t in TEMPLATE), "the old seam needed an even template"
    want_score, _ = _unsplit("CC", True)
    got = _split("CC", True)
    assert _relative(got.score, want_score).max() < 1e-5


def test_scalar_leaves_sum_over_boxes():
    plan = _plan(True)
    got = _split("CC", True)
    voxels = sum(int(np.prod(chunk.shape)) for chunk in plan.chunks)
    assert float(got.square.count) == voxels * _rotations().shape[0]
    assert float(got.square.total) > 0.0


def test_only_the_planned_boxes_are_read():
    plan = _plan(True)
    reader = ArrayReader(_data()[0])
    _split("CC", True, reader=reader)

    low, high = target_padding(TEMPLATE, True)
    want = [
        tuple(
            slice(max(0, s - l), min(m, s + n + h))
            for s, n, l, h, m in zip(box.start, box.shape, low, high, TARGET)
        )
        for box in plan.chunks
    ]
    assert reader.reads == want
    volumes = [int(np.prod(reader.data[r].shape)) for r in reader.reads]
    assert max(volumes) < int(np.prod(TARGET))


HETEROGENEOUS = [
    (slice(0, 99), slice(0, 40), slice(0, 65)),
    (slice(0, 32), slice(40, 80), slice(0, 65)),
    (slice(32, 99), slice(40, 80), slice(0, 65)),
]


@cache
def _heterogeneous_plan():
    plan = plan_target(
        TARGET,
        TEMPLATE,
        budget=8 << 30,
        regions=HETEROGENEOUS,
        pad_target=True,
        ms=named_score("FLC"),
    )
    assert len(plan.buckets) == len(plan.chunks) > 1
    return plan


def test_multi_bucket_matches_unsplit():
    want_score, _ = _unsplit("CC", True)
    plan = _heterogeneous_plan()
    got = _split("CC", True, plan=plan)
    keep = _comparable(True, plan)
    assert _relative(got.score[keep], want_score[keep]).max() < 1e-5


def _fresh_factory():
    """A factory the memoisation cannot serve, like one closing over arrays."""

    def factory(geom):
        base = max_over_rotations(geom)
        return Reducer(
            init=lambda: base.init(),
            update=lambda *args: base.update(*args),
            finalize=lambda state: base.finalize(state),
            allocate=lambda *args: base.allocate(*args),
            absorb=lambda *args: base.absorb(*args),
        )

    return factory


@pytest.mark.parametrize("heterogeneous", [False, True])
def test_driver_compiles_once_per_bucket(heterogeneous):
    plan = _heterogeneous_plan() if heterogeneous else _plan(True)
    assert (len(plan.chunks) > len(plan.buckets)) is not heterogeneous

    with count_traces(_matched) as traces:
        run(
            _data()[0],
            jnp.asarray(_data()[1]),
            _mask(),
            _rotations(),
            plan,
            ms=named_score("CC"),
            reducer=_fresh_factory(),
            interp_order=ORDER,
        )
    assert traces.n == len(plan.buckets)


def test_streaming_recovers_the_planted_particle():
    target, template, offset = planted_target((99, 80, 65), 12, seed=7)
    plan = plan_target(
        target.shape,
        template.shape,
        budget=SPLIT_BUDGET,
        pad_target=True,
        ms=named_score("FLC"),
    )
    assert len(plan.chunks) > 1

    rotations = _rotations()
    # The identity is what makes the plant recoverable exactly.
    rotations = jnp.concatenate([rotations, jnp.eye(3, dtype=jnp.float32)[None]])

    state = run(
        ArrayReader(target),
        jnp.asarray(template),
        jnp.ones(template.shape, jnp.float32),
        rotations,
        plan,
        ms=named_score("FLC"),
        reducer=_bare,
        interp_order=ORDER,
    )
    # A match at corner ``offset`` is reported at ``offset + anchor``.
    geom = Geometry.build(target.shape, template.shape, pad_target=True)
    want = tuple(np.asarray(offset) + np.asarray(geom.anchor))

    peak = np.unravel_index(int(np.argmax(state.score)), state.score.shape)
    assert peak == want
    assert int(state.index[peak]) == rotations.shape[0] - 1


def test_built_reducer_rejected():
    geom = Geometry.build(TARGET, TEMPLATE)
    with pytest.raises(TypeError):
        _ = run(
            _data()[0],
            jnp.asarray(_data()[1]),
            _mask(),
            _rotations(),
            ms=named_score("CC"),
            reducer=max_over_rotations(geom),
            interp_order=ORDER,
        )


@pytest.mark.parametrize("devices", [object(), 0, (), 10_000])
def test_empty_device_selection_rejected(devices):
    with pytest.raises(ValueError):
        _ = run(
            _data()[0],
            jnp.asarray(_data()[1]),
            _mask(),
            _rotations(),
            _plan(True),
            devices=devices,
            ms=named_score("CC"),
            interp_order=ORDER,
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(target=np.zeros((32, 32, 32), np.float32)),
        dict(template=jnp.zeros((6, 6, 6))),
    ],
)
def test_inputs_must_match_plan(kwargs):
    args = dict(target=_data()[0], template=jnp.asarray(_data()[1]))
    args.update(kwargs)
    with pytest.raises(ValueError):
        _ = run(
            args["target"],
            args["template"],
            None,
            _rotations(),
            _plan(True),
            ms=named_score("CC"),
            interp_order=ORDER,
        )


BATCH_BOX, BATCH_TARGET = 8, 24


@cache
def _batch_setup():
    target, template, _ = planted_target((BATCH_TARGET,) * 3, BATCH_BOX, seed=6)
    geom = Geometry.build(target.shape, template.shape)
    return (
        jnp.asarray(target),
        jnp.asarray(template),
        geom,
        build(
            named_score("CC"),
            max_over_rotations(geom),
            geom,
            ORDER,
            rotation_batch=ROTATION_BATCH,
        ),
    )


def _shifted_ball(shape, offset: float, radius: float):
    """Off-center and distinct per template, so a misbatched mask is visible."""
    center = np.full(len(shape), (shape[0] - 1) / 2.0)
    center[0] += offset
    grid = np.indices(shape) - center.reshape((len(shape),) + (1,) * len(shape))
    return jnp.asarray(np.linalg.norm(grid, axis=0) <= radius, jnp.float32)


def test_batching_over_templates_matches_a_loop():
    target, template, geom, _ = _batch_setup()
    single = build(
        named_score("FLC"),
        max_over_rotations(geom),
        geom,
        ORDER,
        rotation_batch=ROTATION_BATCH,
    )
    batched = build(
        named_score("FLC"),
        max_over_rotations(geom),
        geom,
        ORDER,
        rotation_batch=ROTATION_BATCH,
        batch=("template",),
    )

    templates = jnp.stack([template, 2.0 * template, template[::-1]])
    masks = jnp.stack(
        [_shifted_ball(template.shape, off, 3.0) for off in (-1.5, 0.0, 1.5)]
    )
    rng = np.random.default_rng(5)
    nulls = jnp.asarray(rng.normal(size=templates.shape), dtype=jnp.float32)
    rotations = random_rotations(4, 3, 0)

    out = batched(target, templates, masks, rotations, None, background=nulls)
    assert out.score.shape == (3,) + geom.fast_shape

    for i in range(3):
        want = single(
            target, templates[i], masks[i], rotations, None, background=nulls[i]
        )
        assert np.allclose(
            out.score[i], want.score, atol=1e-4 * float(want.score.max())
        )
        assert np.array_equal(out.index[i], want.index)

    # Otherwise the batch axis could carry three copies of one answer.
    assert not np.allclose(out.score[0], out.score[1])
    assert not np.allclose(out.score[0], out.score[2])


@pytest.mark.parametrize("batch", [("target",), ("target", "template")])
def test_batching_over_targets_matches_a_loop(batch):
    target, template, geom, _ = _batch_setup()
    single = build(
        named_score("MCC"),
        max_over_rotations(geom),
        geom,
        ORDER,
        rotation_batch=ROTATION_BATCH,
    )
    batched = build(
        named_score("MCC"),
        max_over_rotations(geom),
        geom,
        ORDER,
        rotation_batch=ROTATION_BATCH,
        batch=batch,
    )

    targets = jnp.stack([target, target[::-1]])
    target_masks = jnp.stack(
        [_shifted_ball(target.shape, off, 9.0) for off in (-2.5, 2.5)]
    )
    templates = jnp.stack([template, template[:, ::-1]])
    masks = jnp.stack([_shifted_ball(template.shape, off, 3.0) for off in (1.5, -1.5)])
    rotations = random_rotations(4, 3, 0)

    if "template" in batch:
        out = batched(targets, templates, masks, rotations, None, target_masks)
        assert out.score.shape == (2, 2) + geom.fast_shape
        assert not np.allclose(out.score[0, 0], out.score[0, 1])
    else:
        templates, masks = templates[:1], masks[:1]
        out = batched(targets, templates[0], masks[0], rotations, None, target_masks)
        assert out.score.shape == (2,) + geom.fast_shape

    score = out.score.reshape((2, len(templates)) + geom.fast_shape)
    for i in range(2):
        for j in range(len(templates)):
            want = single(
                targets[i], templates[j], masks[j], rotations, None, target_masks[i]
            )
            assert np.allclose(
                score[i, j], want.score, atol=1e-4 * float(want.score.max())
            )
    assert not np.allclose(score[0, 0], score[1, 0])


@pytest.mark.parametrize("k", [1, 2, 4])
def test_template_batch_transforms_target_once(k):
    target, template, geom, _ = _batch_setup()
    batched_program = _matched.lower(
        target,
        jnp.stack([(i + 1.0) * template for i in range(k)]),
        jnp.ones((k,) + template.shape, jnp.float32),
        random_rotations(2, 3, 0),
        None,
        None,
        None,
        ms=named_score("CC"),
        reducer=max_over_rotations(geom),
        geom=geom,
        interp_order=ORDER,
        rotation_batch=ROTATION_BATCH,
        batch=("template",),
    ).as_text()

    # XLA's fft or the host library's forward custom call, whichever runs here.
    shapes = re.findall(
        r"call @(?:fft[_0-9]*|pytme_host_rfft)\((?:%\S+)\)(?: \{.*?\})? : "
        r"\(tensor<([0-9x]+)x[a-z0-9<>]",
        batched_program,
    )
    ranks = [len(s.split("x")) for s in shapes]
    assert ranks, "no transform was found, so the pattern stopped matching"
    assert ranks.count(geom.ndim) == 1
    assert all(r > geom.ndim for r in ranks if r != geom.ndim)


def test_unknown_batch_axis_rejected():
    target, template, geom, _ = _batch_setup()
    with pytest.raises(ValueError):
        _ = build(
            named_score("CC"),
            max_over_rotations(geom),
            geom,
            ORDER,
            rotation_batch=ROTATION_BATCH,
            batch=("rotations",),
        )(target, template, None, random_rotations(2, 3, 0), None)


def _planted_split(k=6):
    """Four plants, three in boxes whose origin is non zero on every axis."""
    rng = np.random.default_rng(11)
    target = rng.normal(size=TARGET).astype(np.float32) * 0.1
    template = np.asarray(_data()[1])

    offsets = [(6, 8, 5), (60, 12, 40), (30, 55, 20), (75, 60, 45)]
    for offset in offsets:
        region = tuple(slice(o, o + t) for o, t in zip(offset, TEMPLATE))
        target[region] += 5.0 * template
    return target, template, offsets


def _top(state, n):
    score = np.asarray(state.score)
    order = np.argsort(-score)[:n]
    return {tuple(int(x) for x in np.asarray(state.position)[i]) for i in order}


def _peaks(state):
    real = np.asarray(state.score) > -np.inf
    return {tuple(int(x) for x in p) for p in np.asarray(state.position)[real]}


@pytest.mark.parametrize(
    "factory",
    [
        partial(max_filter_peaks, k=6, min_distance=5),
        partial(recursive_masking_peaks, k=6, min_distance=5),
    ],
    ids=["max_filter", "recursive_masking"],
)
def test_streaming_peak_reducer_matches_unsplit(factory):
    target, template, _ = _planted_split()
    plan = _plan(True)

    geom = Geometry.build(TARGET, TEMPLATE, pad_target=True)
    want = build(
        named_score("CC"), factory(geom), geom, ORDER, rotation_batch=ROTATION_BATCH
    )(
        jnp.asarray(_padded(target, True)),
        jnp.asarray(template),
        _mask(),
        _rotations(),
        None,
    )
    got = run(
        target,
        jnp.asarray(template),
        _mask(),
        _rotations(),
        plan,
        ms=named_score("CC"),
        reducer=factory,
        interp_order=ORDER,
    )

    assert len(_peaks(want)) >= 4, "the reference has to have found something"

    # The four plants only. Below them the two disagree on which noise peaks fill the
    # remaining slots, since a fold suppresses on the grid of _accumulate.
    assert _top(got, 4) == _top(want, 4)
    assert len(_top(got, 4)) == 4


def test_max_over_translations_streams_and_agrees():
    target, template, _ = _planted_split()
    plan = _plan(True)
    factory = partial(max_over_translations, n_rotations=_rotations().shape[0])

    geom = Geometry.build(TARGET, TEMPLATE, pad_target=True)
    want = build(
        named_score("CC"), factory(geom), geom, ORDER, rotation_batch=ROTATION_BATCH
    )(
        jnp.asarray(_padded(target, True)),
        jnp.asarray(template),
        _mask(),
        _rotations(),
        None,
    )
    got = run(
        target,
        jnp.asarray(template),
        _mask(),
        _rotations(),
        plan,
        ms=named_score("CC"),
        reducer=factory,
        interp_order=ORDER,
    )

    assert got.score.shape == (_rotations().shape[0],)
    assert np.allclose(got.score, np.asarray(want.score), rtol=1e-5)


def _seeds(offsets):
    center = np.asarray(offsets) + np.asarray(TEMPLATE) // 2
    return Poses(
        rotation=jnp.asarray(np.stack([np.eye(3)] * len(offsets)), jnp.float32),
        translation=jnp.asarray(center, jnp.int32),
    )


def test_constrained_streams_and_agrees():
    target, template, offsets = _planted_split()
    plan = _plan(True)
    factory = partial(constrained, seeds=_seeds(offsets), radius=3.0)

    geom = Geometry.build(TARGET, TEMPLATE, pad_target=True)
    want = build(
        named_score("CC"), factory(geom), geom, ORDER, rotation_batch=ROTATION_BATCH
    )(
        jnp.asarray(_padded(target, True)),
        jnp.asarray(template),
        _mask(),
        _rotations(),
        None,
    )
    got = run(
        target,
        jnp.asarray(template),
        _mask(),
        _rotations(),
        plan,
        ms=named_score("CC"),
        reducer=factory,
        interp_order=ORDER,
    )

    want_score = np.asarray(want.score)
    accepted = np.isfinite(want_score)
    assert 0 < accepted.mean() < 0.01, "the constraint has to bite"

    # constrained keeps its result step, so got is the on-disk tuple with score first.
    got_score = np.asarray(got[0])

    keep = _comparable(True, plan)
    assert np.all(np.isneginf(got_score[~accepted & keep]))

    compare = accepted & keep
    assert compare.sum() > 100, "too few accepted positions to compare"
    assert _relative(got_score[compare], want_score[compare]).max() < 1e-5


@pytest.mark.parametrize("radius", [3.0, (1.0, 2.0, 3.0)])
def test_constrained_seed_split_matches_unsplit(
    radius: float | tuple[float, ...],
):
    shape, template_shape = (24, 20, 16), (5, 5, 5)
    rng = np.random.default_rng(19)
    target = rng.normal(size=shape).astype(np.float32)
    template = rng.normal(size=template_shape).astype(np.float32)
    identity = np.eye(3, dtype=np.float32)
    turned = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], np.float32)
    rotations = np.stack([identity, turned])
    seeds = Poses(
        rotation=np.stack([identity, turned, identity, turned]),
        translation=np.array([[11, 10, 8], [12, 10, 8], [0, 0, 0], [23, 19, 15]]),
    )
    factory = partial(constrained, seeds=seeds, radius=radius, cone_angle=20.0)
    regions = [
        (slice(start, start + 12), slice(0, 20), slice(0, 16)) for start in (0, 12)
    ]
    plans = [
        plan_target(
            shape, template_shape, budget=None, pad_target=True, ms=named_score("FLC")
        ),
        plan_target(
            shape,
            template_shape,
            budget=1 << 30,
            regions=regions,
            pad_target=True,
            ms=named_score("FLC"),
        ),
    ]
    assert len(plans[1].chunks) == 2
    results = [
        run(
            target,
            template,
            None,
            rotations,
            plan,
            ms=named_score("CC"),
            reducer=factory,
            interp_order=1,
        )
        for plan in plans
    ]

    whole, split = results
    accepted = np.isfinite(whole.scores)
    assert accepted.any() and not accepted.all()
    np.testing.assert_array_equal(np.isfinite(split.scores), accepted)
    np.testing.assert_allclose(
        split.scores[accepted], whole.scores[accepted], rtol=1e-4, atol=1e-4
    )
    np.testing.assert_array_equal(split.rotation_index, whole.rotation_index)


def test_inverting_the_target_happens_per_box():
    target, template = _data()
    reader = ArrayReader(target)
    got = run(
        reader,
        jnp.asarray(template),
        _mask(),
        _rotations(),
        _plan(True),
        ms=named_score("CC"),
        reducer=_bare,
        interp_order=ORDER,
        invert_target=True,
    )
    want = _split("CC", True, reader=-target)

    assert _relative(np.asarray(got.score), np.asarray(want.score)).max() < 1e-5
    assert np.array_equal(np.asarray(got.index), np.asarray(want.index))
    assert len(reader.reads) == len(_plan(True).chunks)
    assert max(int(np.prod(reader.data[r].shape)) for r in reader.reads) < int(
        np.prod(TARGET)
    )


class _Recorder(ComposableFilter):
    def __init__(self, value: float = 0.5):
        self.value = value
        self.seen = []

    def _evaluate(self, shape, **kwargs):
        self.seen.append(tuple(shape))
        return {"data": np.full(tuple(shape), self.value, np.float32), "shape": shape}


def _filtered(template_filter=None, target_filter=None):
    target, template = _data()
    return run(
        target,
        jnp.asarray(template),
        _mask(),
        _rotations(),
        _plan(True),
        ms=named_score("CC"),
        reducer=_bare,
        interp_order=ORDER,
        template_filter=template_filter,
        target_filter=target_filter,
    )


def test_target_filter_evaluated_once_per_bucket():
    plan = _plan(True)
    chain = _Recorder()
    _filtered(target_filter=Compose([chain]))

    want = {geom.fast_shape for geom in plan.buckets}
    assert len(plan.buckets) < len(plan.chunks)
    assert set(chain.seen) == want
    assert len(chain.seen) == len(plan.buckets)


@pytest.mark.parametrize("which", ["template_filter", "target_filter"])
def test_filter_built_on_dispatch_device(which):
    device = jax.devices()[0]
    chain = _Recorder()
    defaults = []
    evaluate = chain._evaluate

    def recording(shape, **kwargs):
        defaults.append(jax.config.jax_default_device)
        return evaluate(shape, **kwargs)

    chain._evaluate = recording
    target, template = _data()
    run(
        target,
        jnp.asarray(template),
        _mask(),
        _rotations(),
        _plan(True),
        devices=(device,),
        ms=named_score("CC"),
        reducer=_bare,
        interp_order=ORDER,
        **{which: Compose([chain])},
    )

    assert defaults and all(d == device for d in defaults)


def test_device_keeps_only_current_bucket_filter():
    from tme.runtime.match import _CurrentPerDevice

    built = []
    holder = _CurrentPerDevice(lambda key, device: built.append((key, device)) or key)
    first, second = object(), object()

    assert holder("a", first) == "a"
    assert holder("a", first) == "a"
    assert holder("b", first) == "b"
    assert holder("b", second) == "b"

    assert built == [("a", first), ("b", first), ("b", second)]
    assert holder.held == {id(first): ("b", "b"), id(second): ("b", "b")}


def test_template_filter_uses_template_box():
    plan = _plan(True)
    chain = _Recorder()
    _filtered(template_filter=Compose([chain]))

    assert tuple(plan.template_shape) == TEMPLATE
    assert chain.seen == [TEMPLATE] * len(plan.chunks)


class _Noise(ComposableFilter):
    def __init__(self, seed: int):
        self.seed = seed

    def _evaluate(self, shape, **kwargs):
        rng = np.random.default_rng(self.seed)
        return {"data": rng.random(tuple(shape)).astype(np.float32), "shape": shape}


@pytest.mark.parametrize("score", ["CC", "FLCSphericalMask"])
def test_target_filter_matches_host_reference(score):
    target, template = _data()
    plan = plan_target(
        TARGET, TEMPLATE, budget=1 << 30, pad_target=False, ms=named_score("FLC")
    )
    assert len(plan.chunks) == 1, "the references only line up on an unsplit plan"

    geom = Geometry.build(plan.chunks[0].shape, TEMPLATE, pad_target=False)
    chain = Compose([_Noise(5)])
    filt = np.asarray(evaluate_filter(chain, geom.fast_shape))

    def _go(data, target_filter):
        return run(
            np.asarray(data, np.float32),
            jnp.asarray(template),
            _mask(),
            _rotations(),
            plan,
            ms=named_score(score),
            reducer=_bare,
            interp_order=ORDER,
            target_filter=target_filter,
        )

    got, want, plain = (
        np.asarray(x.score)
        for x in (
            _go(target, chain),
            _go(_filtered_at(target, filt, geom.fast_shape), None),
            _go(target, None),
        )
    )
    assert _relative(got, want).max() < 1e-5
    assert _relative(got, plain).max() > 1e-2, "the filter has to change the score"


def _filtered_at(target, filt, fast_shape):
    inside = tuple(slice(0, n) for n in target.shape)
    padded = np.zeros(fast_shape, np.float32)
    padded[inside] = target
    out = np.fft.irfftn(np.fft.rfftn(padded) * np.asarray(filt), s=fast_shape)
    return out[inside].astype(np.float32)


class TestPerBoxTemplateFilter:
    @staticmethod
    def _chain_at(spacing, defocus=30000.0):
        from tme.filters import CTF, Compose, ReconstructFromTilt, Wedge
        from tme.io.tilts import TiltGeometry

        geometry = TiltGeometry(np.linspace(-60.0, 60.0, 11), tilt_axis="y", beam="z")
        return Compose(
            [
                Wedge(
                    geometry=geometry,
                    weight_type="angle",
                    spacing=spacing,
                ),
                CTF(
                    defocus=(defocus,) * 11,
                    geometry=geometry,
                    spacing=spacing,
                ),
                ReconstructFromTilt(geometry=geometry),
            ]
        )

    @classmethod
    def _chain(cls, defocus=30000.0):
        return cls._chain_at(4.0, defocus)

    def test_full_target_box_matches_unpositioned_filter(self):
        from tme.runtime.plan import TargetChunk

        chain = self._chain()
        shape, target = (16, 16, 16), (48, 48, 48)
        whole = TargetChunk(shape=target, start=(0, 0, 0))
        assert whole.centered_position(target) == (0, 0, 0)

        np.testing.assert_allclose(
            np.asarray(
                evaluate_filter(
                    chain, shape, centered_position=whole.centered_position(target)
                )
            ),
            np.asarray(evaluate_filter(chain, shape)),
            atol=1e-6,
        )

    def test_ctf_filter_built_per_box(self):
        from tme.runtime.match import _dispatches
        from tme.runtime.plan import plan_target

        target, shape = (64, 64, 64), (16, 16, 16)
        plan = plan_target(
            target, shape, budget=6 << 20, pad_target=True, ms=named_score("FLC")
        )
        assert len(plan.chunks) > 1, "fixture must split, else nothing is covered"

        rotations = random_rotations(2)
        dispatches = _dispatches(
            plan,
            max_over_rotations,
            named_score("CC"),
            ORDER,
            rotations,
            ((0, 2),),
            template_filter=self._chain(),
        )
        by_box = {}
        for dispatch in dispatches:
            got = by_box.setdefault(dispatch.target_chunk, dispatch.template_filter)
            assert dispatch.template_filter is got, "one box, one filter"
        assert len(by_box) == len(plan.chunks)
        by_box = {box: build() for box, build in by_box.items()}
        assert all(filt is not None for filt in by_box.values())

        # Tilted about y, so a box displaced along y sits at the same defocus.
        groups = {}
        for box, filt in by_box.items():
            pos = box.centered_position(target)
            groups.setdefault((pos[0], pos[2]), []).append(np.asarray(filt))
        assert len(groups) > 1, "fixture must place boxes at different defoci"
        for same in groups.values():
            for other in same[1:]:
                np.testing.assert_allclose(other, same[0], rtol=1e-6)
        heads = [v[0] for v in groups.values()]
        for i in range(1, len(heads)):
            assert not np.allclose(heads[0], heads[i])

    def test_non_ctf_filter_box_invariant(self):
        from tme.filters import Compose, ReconstructFromTilt, Wedge
        from tme.io.tilts import TiltGeometry
        from tme.runtime.match import _dispatches
        from tme.runtime.plan import plan_target

        geometry = TiltGeometry(np.linspace(-60.0, 60.0, 11), tilt_axis="y", beam="z")
        chain = Compose(
            [
                Wedge(geometry=geometry, weight_type="angle", spacing=4.0),
                ReconstructFromTilt(geometry=geometry),
            ]
        )
        target, shape = (64, 64, 64), (16, 16, 16)
        plan = plan_target(
            target, shape, budget=6 << 20, pad_target=True, ms=named_score("FLC")
        )
        assert len(plan.chunks) > 1, "fixture must split, else nothing is covered"

        dispatches = _dispatches(
            plan,
            max_over_rotations,
            named_score("CC"),
            ORDER,
            random_rotations(2),
            ((0, 2),),
            template_filter=chain,
        )
        positions = {u.target_chunk.centered_position(target) for u in dispatches}
        assert len(positions) > 1, "fixture must place boxes at different positions"

        first = dispatches[0].template_filter()
        assert first is not None
        for dispatch in dispatches:
            np.testing.assert_allclose(
                np.asarray(dispatch.template_filter()), np.asarray(first), rtol=1e-6
            )

    def test_split_filter_improves_deep_particle_score(self):
        from tme.runtime.match import run
        from tme.runtime.plan import plan_target

        chain = self._chain_at(1.0)
        box, target = 16, (128, 128, 128)
        template = blob_template(box, seed=7, ndim=3).astype(np.float32)

        offset = (56, 56, 4)
        depth = tuple(o + box // 2 - t // 2 for o, t in zip(offset, target))
        assert depth[2] < -32, "plant must sit well off the center along the beam"

        seen = np.asarray(
            evaluate_filter(chain, template.shape, centered_position=depth)
        )
        axes = tuple(range(template.ndim))
        planted = np.fft.irfftn(
            np.fft.rfftn(template, axes=axes) * seen, s=template.shape, axes=axes
        )

        rng = np.random.default_rng(3)
        data = rng.normal(scale=0.05 * planted.std(), size=target).astype(np.float32)
        data[tuple(slice(o, o + box) for o in offset)] += planted

        rotations = jnp.eye(3, dtype=jnp.float32)[None]
        scores = {}
        for budget, label in ((1 << 32, "one"), (12 << 20, "split")):
            plan = plan_target(
                target,
                template.shape,
                budget=budget,
                pad_target=True,
                ms=named_score("FLC"),
            )
            scores[label] = np.asarray(
                run(
                    ArrayReader(data),
                    jnp.asarray(template),
                    None,
                    plan=plan,
                    rotations=rotations,
                    ms=named_score("FLC"),
                    reducer=max_over_rotations,
                    interp_order=1,
                    template_filter=chain,
                )[0]
            )[tuple(o + box // 2 for o in offset)]

        assert scores["split"] > scores["one"] + 1e-4


class _Counted:
    def __init__(self, data, name, writes):
        self.data, self.name, self.writes = data, name, writes
        self.shape, self.dtype = data.shape, data.dtype

    def __getitem__(self, key):
        return self.data[key].copy()

    def __setitem__(self, key, value):
        self.writes[self.name] = self.writes.get(self.name, 0) + 1
        self.data[key] = value

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self.data, dtype=dtype)


def _counting_sink(writes):
    def alloc(name, shape, dtype, fill):
        return _Counted(np.full(tuple(shape), fill, dtype=dtype), name, writes)

    return alloc


def _rotation_split_plan(split_target, max_workers):
    shape, box = (16, 14, 12), (5, 5, 5)
    regions = None
    if split_target:
        regions = [
            (slice(start, start + 8), slice(0, 14), slice(0, 12)) for start in (0, 8)
        ]
    return plan_target(
        shape,
        box,
        budget=1 << 30,
        regions=regions,
        max_workers=max_workers,
        pad_target=True,
        ms=named_score("FLC"),
    )


def _rotation_split_run(plan, **kwargs):
    rng = np.random.default_rng(9)
    return run(
        rng.normal(size=plan.target_shape).astype(np.float32),
        rng.normal(size=plan.template_shape).astype(np.float32),
        None,
        random_rotations(8, 3, 8),
        plan,
        ms=named_score("CC"),
        **kwargs,
    )


@pytest.mark.parametrize("split_target", [False, True])
def test_rotation_split_writes_sink_once(split_target):
    plan = _rotation_split_plan(split_target, max_workers=4)
    assert plan.schedule.n_inner > 1

    writes = {}
    got = _rotation_split_run(plan, out=_counting_sink(writes))
    want = _rotation_split_run(plan)

    assert writes and all(n == len(plan.chunks) for n in writes.values())
    np.testing.assert_array_equal(np.asarray(got.scores), np.asarray(want.scores))


@pytest.mark.parametrize("split_target", [False, True])
@pytest.mark.parametrize(
    "reducer,fields",
    [
        (max_over_rotations, ("scores",)),
        (partial(max_filter_peaks, k=5), ("score", "position")),
    ],
    ids=["max", "peaks"],
)
def test_rotation_split_matches_single_group(split_target, reducer, fields):
    split = _rotation_split_plan(split_target, max_workers=4)
    whole = _rotation_split_plan(split_target, max_workers=1)
    assert split.schedule.n_inner > 1 and whole.schedule.n_inner == 1
    assert split.chunks == whole.chunks

    got = _rotation_split_run(split, reducer=reducer)
    want = _rotation_split_run(whole, reducer=reducer)

    for field in fields:
        np.testing.assert_array_equal(
            np.asarray(getattr(got, field)), np.asarray(getattr(want, field))
        )
