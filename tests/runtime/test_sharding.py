"""
Tests for spreading matching and refinement over several devices.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import dataclasses
import inspect
import os
import subprocess
import sys
from functools import cache, partial
from itertools import product
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tme._testing.fixtures import (
    blob_template,
    named_score,
    planted_target,
    random_rotations,
)
from tme._testing.traces import count_traces
from tme.core.geometry import Geometry
from tme.core.match import _matched
from tme.core.reducer import (
    constrained,
    max_filter_peaks,
    max_over_rotations,
    max_over_translations,
    recursive_masking_peaks,
)
from tme.core.transform import rotate
from tme.core.types import Poses
from tme.runtime import match as match_module
from tme.runtime import refine as refine_module
from tme.runtime.match import _dispatches, run
from tme.runtime.plan import plan_poses, plan_target, pose_slices
from tme.runtime.refine import run as refine_run
from tme.runtime.shard import _collect, resolve_devices, split_workers
from tme.runtime.sink import memmap_sink

# CPU devices are emulated and their count is fixed before jax initialises.
EMULATED = 4

N_DEVICES = len(jax.devices())
sharded = pytest.mark.skipif(
    N_DEVICES < 2, reason="requires multiple devices, set JAX_NUM_CPU_DEVICES on CPU"
)

TARGET, TEMPLATE = (99, 80, 65), (12, 12, 12)
SPLIT_BUDGET = 8 << 20
ORDER = 1


def test_sharded_tests_have_multiple_devices():
    if N_DEVICES > 1:
        pytest.skip(f"already running on {N_DEVICES} devices")

    env = dict(os.environ)
    env["JAX_PLATFORMS"] = "cpu"
    env["JAX_NUM_CPU_DEVICES"] = str(EMULATED)

    done = subprocess.run(
        [sys.executable, "-m", "pytest", str(Path(__file__).resolve()), "-q"],
        cwd=Path(__file__).resolve().parents[2],
        env=env,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stdout + done.stderr

    assert "passed" in done.stdout


@cache
def _boxed():
    """A template copy in every box, so a device whose fold is lost loses a peak."""
    plan = plan_target(
        TARGET,
        TEMPLATE,
        budget=SPLIT_BUDGET,
        max_workers=N_DEVICES,
        pad_target=True,
        ms=named_score("FLC"),
    )
    template = blob_template(TEMPLATE[0], seed=5)

    rng = np.random.default_rng(2)
    target = rng.normal(size=TARGET).astype(np.float32) * 0.1

    offsets = []
    for box in plan.chunks:
        # Pushed back to the far face where the box has no room, since a box is only
        # floored at the template shape.
        offset = tuple(
            min(s + n // 2, s + n - t)
            for s, n, t in zip(box.start, box.shape, TEMPLATE)
        )
        target[tuple(slice(o, o + t) for o, t in zip(offset, TEMPLATE))] += (
            5.0 * template
        )
        offsets.append(offset)
    return target, template, tuple(offsets), plan


N_ROTATIONS = 16


@cache
def _single_box():
    """One target box with a template at the first rotation of each group."""
    plan = plan_target(
        TARGET,
        TEMPLATE,
        budget=8 << 30,
        max_workers=N_DEVICES,
        pad_target=True,
        ms=named_score("FLC"),
    )
    assert len(plan.chunks) == 1

    rotations = random_rotations(N_ROTATIONS, 3, 1)
    template = blob_template(TEMPLATE[0], seed=5)

    rng = np.random.default_rng(7)
    target = rng.normal(size=TARGET).astype(np.float32) * 0.1

    offsets, indices = [], []
    positions = product((8, 32, 56, 80), (8, 48), (8, 44))
    groups = pose_slices(N_ROTATIONS, plan.schedule.n_inner)
    for offset, chunk in zip(positions, groups):
        lo = chunk.start
        turned = np.asarray(rotate(jnp.asarray(template), rotations[lo], ORDER))
        target[tuple(slice(o, o + t) for o, t in zip(offset, TEMPLATE))] += 5.0 * turned
        offsets.append(offset)
        indices.append(lo)

    return (
        target,
        jnp.asarray(template),
        rotations,
        plan,
        tuple(offsets),
        tuple(indices),
    )


def _bare(factory):
    """Strips the on-disk ``result``, keeping ``origin`` for ``_needs_origin``."""
    if "origin" in inspect.signature(factory).parameters:

        def wrapped(geom, *, origin):
            return factory(geom, origin=origin)._replace(result=None)
    else:

        def wrapped(geom):
            return factory(geom)._replace(result=None)

    return wrapped


def _run(reducer, data, devices=None, **kwargs):
    target, template, rotations, plan = data
    return run(
        target,
        jnp.asarray(template),
        jnp.ones(TEMPLATE, jnp.float32),
        rotations,
        plan,
        devices=devices,
        ms=named_score("CC"),
        reducer=reducer,
        interp_order=ORDER,
        **kwargs,
    )


@cache
def _refine_job(n: int):
    target, tmpl, offset = planted_target((32,) * 3, 8, seed=6, noise=0.02)
    geom = Geometry.build(target.shape, tmpl.shape)
    anchor = np.add(offset, geom.anchor).astype(np.float64)
    rng = np.random.default_rng(1)
    poses = Poses(
        rotation=np.repeat(np.eye(3, dtype=np.float32)[None], n, axis=0),
        translation=(anchor + rng.uniform(-0.6, 0.6, size=(n, 3))).astype(np.float32),
    )
    return target, tmpl, np.ones(tmpl.shape, np.float32), poses, anchor


def _boxed_job():
    target, template, _, plan = _boxed()
    return target, template, random_rotations(3, 3, 0), plan


def _job(axis: str):
    """One job per work axis, so the axis under test is the one that distributes."""
    return _boxed_job() if axis == "boxes" else _single_box()[:4]


@cache
def _reducer(name: str, axis: str):
    """Memoised, so the distributed run and the reference share one factory."""
    n_rotations = _job(axis)[2].shape[0]
    if name == "max_over_rotations":
        return _bare(max_over_rotations)
    if name == "max_over_translations":
        return partial(max_over_translations, n_rotations=n_rotations)
    if name == "max_filter_peaks":
        return partial(max_filter_peaks, k=8, min_distance=5)
    if name == "recursive_masking":
        return partial(recursive_masking_peaks, k=8, min_distance=5)

    offsets = _boxed()[2]
    seeds = Poses(
        rotation=jnp.asarray(np.stack([np.eye(3)] * len(offsets)), jnp.float32),
        translation=jnp.asarray(
            np.asarray(offsets) + np.asarray(TEMPLATE) // 2, jnp.int32
        ),
    )
    return _bare(partial(constrained, seeds=seeds, radius=3.0))


def _field_names(state) -> tuple[str, ...]:
    """``hasattr`` cannot tell the reducers apart, ``tuple.index`` answers it for all."""
    if hasattr(state, "_fields"):
        return tuple(state._fields)
    return tuple(field.name for field in dataclasses.fields(state))


def _relative(got, want) -> float:
    """``-inf`` positions are compared by pattern, since ``-inf - -inf`` is ``nan``."""
    got, want = np.asarray(got), np.asarray(want)
    finite = np.isfinite(want)
    if not finite.all():
        assert np.array_equal(np.isfinite(got), finite), "rejections have to match"
        got, want = got[finite], want[finite]
    if want.size == 0:
        return 0.0
    return float(np.abs(got - want).max() / np.abs(want).max())


def _assert_agrees(got, want):
    accepted = np.isfinite(np.asarray(want.score))
    scale = float(np.abs(np.asarray(want.score)[accepted]).max())
    assert _relative(got.score, want.score) < 1e-5

    differs = np.asarray(got.index) != np.asarray(want.index)
    assert differs.mean() < 1e-4, "the two runs disagree on more than a stray tie"

    tied = differs & accepted
    gap = np.abs(np.asarray(got.score)[tied] - np.asarray(want.score)[tied])
    assert gap.size == 0 or gap.max() < 1e-6 * scale, "a disagreement that is not a tie"


def _peaks(state, n):
    score = np.asarray(state.score)
    order = np.argsort(-score)[:n]
    return {tuple(int(x) for x in np.asarray(state.position)[i]) for i in order}


def _units_of(plan, rotations, reducer, n_devices):
    groups = pose_slices(rotations.shape[0], plan.schedule[1])
    return _dispatches(plan, reducer, named_score("CC"), ORDER, rotations, groups)


@sharded
def test_unplanned_background_device_count_invariant():
    rng = np.random.default_rng(4)
    target = rng.normal(size=(20, 18, 16)).astype(np.float32)
    template = rng.normal(size=(8, 8, 8)).astype(np.float32)
    background = rng.normal(size=template.shape).astype(np.float32)
    rotations = random_rotations(4, 3, 1)

    def match(devices):
        return run(
            target,
            template,
            None,
            rotations,
            None,
            devices=devices,
            ms=named_score("FLC"),
            background=background,
        ).scores

    np.testing.assert_allclose(match(N_DEVICES), match(1), atol=1e-6)


@sharded
def test_each_dispatched_box_contains_a_planted_template():
    target, template, offsets, plan = _boxed()
    rotations = random_rotations(3, 3, 0)
    assert len(plan.chunks) > N_DEVICES

    dispatches = _units_of(plan, rotations, max_over_rotations, N_DEVICES)
    assert len(dispatches) >= N_DEVICES, "a device would sit idle for the whole run"
    for index, dispatch in enumerate(dispatches):
        held = {
            offset
            for offset in offsets
            if all(
                s <= o and o + t <= s + n
                for s, n, o, t in zip(
                    dispatch.target_chunk.start,
                    dispatch.target_chunk.shape,
                    offset,
                    TEMPLATE,
                )
            )
        }
        assert held, f"dispatch {index} covers a box holding no plant"


@pytest.fixture(scope="module")
def constrained_box_results():
    reducer, data = _reducer("constrained", "boxes"), _boxed_job()
    want = _run(reducer, data)
    rejected = np.isneginf(np.asarray(want.score))
    assert 0.95 < rejected.mean() < 1.0, "the constraint has to bite"
    return want, _run(reducer, data, devices=N_DEVICES)


@sharded
@pytest.mark.parametrize("axis", ["boxes", "rotations"])
@pytest.mark.parametrize(
    "name",
    [
        "max_over_rotations",
        "max_over_translations",
        "max_filter_peaks",
        "recursive_masking",
        "constrained",
    ],
)
def test_in_loop_reducers_match_single_device(name, axis, request):
    if (name, axis) == ("constrained", "boxes"):
        want, got = request.getfixturevalue("constrained_box_results")
    else:
        data = _job(axis)
        want = _run(_reducer(name, axis), data)
        got = _run(_reducer(name, axis), data, devices=N_DEVICES)

    if "position" in _field_names(got):
        # The plants only. Below them the fold suppresses on the ``_accumulate`` grid,
        # which a different partition of the work changes.
        n = 8 if axis == "boxes" else len(_single_box()[4])
        assert len(_peaks(got, n)) == n
        assert _peaks(got, n) == _peaks(want, n)
        return

    if "index" in _field_names(got):
        assert name == "constrained" or np.all(np.isfinite(got.score))
        assert np.array_equal(
            np.isneginf(np.asarray(got.score)), np.isneginf(np.asarray(want.score))
        )
        _assert_agrees(got, want)
        assert float(got.square.count) == float(want.square.count)
        assert _relative(got.square.total, want.square.total) < 1e-5
        return

    assert got.score.shape == want.score.shape
    assert _relative(got.score, want.score) < 1e-5
    assert _relative(got.mean_square, want.mean_square) < 1e-5


@sharded
def test_distributed_file_sink():
    want = _run(_bare(max_over_rotations), _boxed_job(), out=memmap_sink)
    got = _run(
        _bare(max_over_rotations), _boxed_job(), devices=N_DEVICES, out=memmap_sink
    )

    assert isinstance(want.score, np.memmap), "the sink has to have been used"
    _assert_agrees(got, want)


@sharded
def test_each_rotation_group_recovers_its_planted_template():
    _, _, _, plan, offsets, indices = _single_box()
    groups = pose_slices(N_ROTATIONS, plan.schedule.n_inner)
    assert len(groups) == min(N_DEVICES, N_ROTATIONS)
    assert len(offsets) == len(groups)

    state = _run(_bare(max_over_rotations), _job("rotations"))
    score, index = np.asarray(state.score), np.asarray(state.index)

    for offset, rotation_index, chunk in zip(offsets, indices, groups):
        lo, hi = chunk.start, chunk.stop
        region = tuple(slice(o, o + t) for o, t in zip(offset, TEMPLATE))
        peak = np.unravel_index(int(np.argmax(score[region])), score[region].shape)
        found = int(index[region][peak])
        assert lo <= found < hi, f"rotation {found} at {offset} is outside [{lo}, {hi})"
        assert found == rotation_index


def test_every_slot_launches_on_its_own_thread():
    import time

    from tme.runtime.shard import stream

    def launch(dispatch, device):
        time.sleep(0.25)
        return jnp.full((1,), dispatch, jnp.float32)

    start = time.monotonic()
    got = {d: float(s[0]) for d, s in stream(range(4), (None,) * 4, launch)}
    assert time.monotonic() - start < 0.6
    assert got == {d: float(d) for d in range(4)}


@sharded
def test_fast_device_runs_independently():
    import time

    from tme.runtime.shard import stream

    seconds = [0.8] + [0.05] * 5

    def hold(x, s):
        time.sleep(float(s))
        return x

    @jax.jit
    def slow(x, s):
        return jax.pure_callback(hold, jax.ShapeDtypeStruct(x.shape, x.dtype), x, s)

    def launch(dispatch, device):
        x = jax.device_put(np.full(1, dispatch, np.float32), device)
        return slow(x, jax.device_put(np.float32(seconds[dispatch]), device))

    ring = jax.devices()[:2]
    for device in ring:
        jax.block_until_ready(launch(1, device))

    order = [d for d, _ in stream(range(len(seconds)), ring, launch)]
    assert order[-1] == 0


def test_collect_releases_device_buffers():
    state = {"score": jnp.ones((4, 4)), "index": jnp.zeros((4, 4), jnp.int32)}
    leaves = jax.tree.leaves(state)

    host = _collect(state)

    assert all(leaf.is_deleted() for leaf in leaves)
    assert all(isinstance(x, np.ndarray) for x in jax.tree.leaves(host))
    assert np.array_equal(host["score"], np.ones((4, 4), np.float32))


@sharded
def test_device_compiles_once_per_bucket():
    _, _, _, plan = _boxed()
    assert len(plan.chunks) > len(plan.buckets)

    with count_traces(_matched) as traces:
        _run(_bare(max_over_rotations), _boxed_job(), devices=N_DEVICES)

    # A bound, since a device taking work as soon as it is free may never see a bucket.
    assert len(plan.buckets) <= traces.n <= len(plan.buckets) * N_DEVICES


def test_split_workers_assigns_spare_workers_to_rotations():
    assert split_workers(4, 4) == (4, 1)
    assert split_workers(8, 4) == (4, 1)
    assert split_workers(1, 4) == (1, 4)
    assert split_workers(6, 4) == (2, 2)
    assert split_workers(9, 6) == (3, 2)

    for n_chunks in range(1, 30):
        for n_workers in range(1, 9):
            n_outer, n_inner = split_workers(n_chunks, n_workers)
            assert n_outer * n_inner == n_workers
            assert (n_chunks * n_inner) % n_workers == 0


def test_split_workers_without_rotations_assigns_per_chunk():
    assert split_workers(1, 4, split_rotations=False) == (1, 1)
    assert split_workers(3, 4, split_rotations=False) == (3, 1)
    assert split_workers(6, 4, split_rotations=False) == (4, 1)


@sharded
def test_run_rejects_devices_exceeding_plan():
    plan = plan_target(
        TARGET,
        TEMPLATE,
        budget=8 << 30,
        max_workers=1,
        pad_target=True,
        ms=named_score("FLC"),
    )
    assert plan.schedule == (1, 1)

    data = (
        np.zeros(TARGET, np.float32),
        blob_template(TEMPLATE[0], seed=5),
        random_rotations(2, 3, 0),
        plan,
    )
    with pytest.raises(ValueError):
        _run(_bare(max_over_rotations), data, devices=N_DEVICES)


def test_run_uses_planned_rotation_split(monkeypatch):
    plan = plan_target(
        TARGET,
        TEMPLATE,
        budget=8 << 30,
        max_workers=4,
        pad_target=True,
        ms=named_score("FLC"),
    )
    assert plan.schedule == (1, 4)

    asked, real = [], match_module.pose_slices
    monkeypatch.setattr(
        match_module,
        "pose_slices",
        lambda n_rotations, n_parts: (
            asked.append(n_parts) or real(n_rotations, n_parts)
        ),
    )

    data = (
        np.zeros(TARGET, np.float32),
        blob_template(TEMPLATE[0], seed=5),
        random_rotations(N_ROTATIONS, 3, 1),
        plan,
    )
    _run(_bare(max_over_rotations), data)
    assert asked == [4]


def test_driver_uses_planned_rotation_split():
    corners = [(0, 0, 0), (24, 0, 0), (48, 0, 0), (0, 24, 0), (24, 24, 0), (48, 24, 0)]
    boxes = [tuple(slice(o, o + 24) for o in corner) for corner in corners]
    plan = plan_target(
        TARGET,
        TEMPLATE,
        budget=8 << 30,
        regions=boxes,
        max_workers=4,
        pad_target=True,
        ms=named_score("FLC"),
    )
    assert plan.schedule == (2, 2)

    rotations = random_rotations(N_ROTATIONS, 3, 1)
    groups = pose_slices(N_ROTATIONS, plan.schedule[1])
    dispatches = _dispatches(
        plan,
        _bare(max_over_rotations),
        named_score("CC"),
        ORDER,
        rotations,
        groups,
    )
    assert len(groups) == 2
    assert len(dispatches) == 2 * len(plan.chunks)
    assert {dispatch.rotation_chunk for dispatch in dispatches} == set(groups)


def test_split_workers_keeps_unequal_boxes_off_one_worker():
    assert split_workers(5, 4, uniform=False) == (4, 1)
    assert split_workers(6, 4, uniform=False) == (4, 1)
    assert split_workers(9, 6, uniform=False) == (6, 1)

    # Fewer boxes than workers caps n_outer at a divisor no larger than the box count.
    assert split_workers(3, 4, uniform=False) == (2, 2)
    assert split_workers(1, 8, uniform=False) == (1, 8)

    # Where the boxes already divide the workers the two rules cannot differ.
    for n_chunks, n_workers in [(4, 4), (8, 4), (1, 4), (2, 8)]:
        assert split_workers(n_chunks, n_workers) == split_workers(
            n_chunks, n_workers, uniform=False
        )

    for n_chunks in range(1, 30):
        for n_workers in range(1, 9):
            n_outer, n_inner = split_workers(n_chunks, n_workers, uniform=False)
            assert n_outer * n_inner == n_workers
            assert n_outer <= n_chunks


@pytest.mark.parametrize("counts", [(0, 4), (4, 0), (-1, 4), (4, -2)])
def test_split_workers_rejects_counts_below_one(counts):
    with pytest.raises(ValueError):
        split_workers(*counts)


@pytest.mark.parametrize("spec", [object(), 0, -1, (), None, 10_000])
def test_resolve_devices_rejects_invalid_spec(spec):
    with pytest.raises(ValueError):
        resolve_devices(spec)


def test_resolve_devices_accepts_count_platform_and_list():
    found = jax.devices()
    assert resolve_devices(True) == tuple(found)
    assert resolve_devices(1) == (found[0],)
    assert resolve_devices("cpu") == tuple(jax.devices("cpu"))
    assert resolve_devices([found[0]]) == (found[0],)


@sharded
def test_distributed_refinement_matches_single_device():
    n = 8
    target, tmpl, mask, poses, anchor = _refine_job(n)
    shared = dict(ms=named_score("FLC"), search_radius=2, interp_order=1, steps=5)

    one = refine_run(
        target,
        tmpl,
        mask,
        poses,
        plan_poses(
            n,
            tmpl.shape,
            None,
            search_radius=2,
            pose_batch=n,
            max_workers=1,
            ms=named_score("FLC"),
        ),
        devices=jax.devices()[:1],
        **shared,
    )
    many = refine_run(
        target,
        tmpl,
        mask,
        poses,
        plan_poses(
            n,
            tmpl.shape,
            None,
            search_radius=2,
            pose_batch=2,
            max_workers=N_DEVICES,
            ms=named_score("FLC"),
        ),
        devices=jax.devices()[:N_DEVICES],
        **shared,
    )

    got = np.asarray(many.poses.translation)
    assert np.allclose(got, np.asarray(one.poses.translation), atol=1e-4)
    assert np.allclose(many.score, one.score, atol=1e-5)
    # Starts collapsed onto one answer would pass however the results were ordered.
    spread = np.linalg.norm(got - anchor, axis=1)
    assert spread.max() - spread.min() > 0.1


@sharded
def test_unplanned_rotations_use_all_devices(monkeypatch):
    target, template, rotations, _ = _job("rotations")
    asked, real = [], match_module.pose_slices
    monkeypatch.setattr(
        match_module, "pose_slices", lambda n, k: asked.append(k) or real(n, k)
    )
    _run(
        _bare(max_over_rotations),
        (target, template, rotations, None),
        devices=jax.devices(),
    )
    assert asked == [N_DEVICES]

    n = 8
    target, tmpl, mask, refine_poses, _ = _refine_job(n)
    shared = dict(ms=named_score("FLC"), search_radius=2, interp_order=1, steps=5)
    placed, original = [], refine_module.Replicated.__call__
    monkeypatch.setattr(
        refine_module.Replicated,
        "__call__",
        lambda self, device: placed.append(device) or original(self, device),
    )
    many = refine_run(
        target, tmpl, mask, refine_poses, None, devices=jax.devices(), **shared
    )
    assert len(set(placed)) == N_DEVICES, (
        "a specimen on every device means every device got a chunk"
    )
    one = refine_run(
        target,
        tmpl,
        mask,
        refine_poses,
        plan_poses(
            n,
            tmpl.shape,
            None,
            search_radius=2,
            pose_batch=n,
            max_workers=1,
            ms=named_score("FLC"),
        ),
        **shared,
    )
    assert np.allclose(many.poses.translation, one.poses.translation, atol=1e-4)
    assert np.allclose(many.score, one.score, atol=1e-5)


@sharded
def test_refine_rejects_devices_exceeding_plan():
    target, tmpl, mask, poses, _ = _refine_job(4)
    shared = dict(ms=named_score("FLC"), search_radius=2, interp_order=1, steps=1)

    with pytest.raises(ValueError):
        refine_run(
            target,
            tmpl,
            mask,
            poses,
            plan_poses(
                4,
                tmpl.shape,
                None,
                search_radius=2,
                pose_batch=2,
                max_workers=1,
                ms=named_score("FLC"),
            ),
            devices=jax.devices()[:2],
            **shared,
        )
    refine_run(
        target,
        tmpl,
        mask,
        poses,
        plan_poses(
            4,
            tmpl.shape,
            None,
            search_radius=2,
            pose_batch=1,
            max_workers=4,
            ms=named_score("FLC"),
        ),
        devices=jax.devices()[:2],
        **shared,
    )


@sharded
def test_refine_defaults_to_single_specimen(monkeypatch):
    n = 8
    target, tmpl, mask, poses, _ = _refine_job(n)
    shared = dict(ms=named_score("FLC"), search_radius=2, interp_order=1, steps=5)
    plan = plan_poses(
        n,
        tmpl.shape,
        None,
        search_radius=2,
        pose_batch=2,
        max_workers=N_DEVICES,
        ms=named_score("FLC"),
    )
    assert len(plan.chunks) >= N_DEVICES, "the two cases need to genuinely differ"

    asked = []
    original = refine_module.Replicated.__call__

    def recorded(self, device):
        asked.append(device)
        return original(self, device)

    monkeypatch.setattr(refine_module.Replicated, "__call__", recorded)

    refine_run(target, tmpl, mask, poses, plan, **shared)
    assert set(asked) == {None}, "omitting devices should take the local path"

    asked.clear()
    refine_run(target, tmpl, mask, poses, plan, devices=jax.devices(), **shared)
    assert len(set(asked)) > 1, "devices=... should place a specimen per device"


@sharded
def test_refine_trims_devices_to_its_own_plan():
    target, tmpl, mask, poses, _ = _refine_job(1)
    out = refine_run(
        target,
        tmpl,
        mask,
        poses,
        None,
        devices=jax.devices(),
        ms=named_score("FLC"),
        search_radius=2,
        interp_order=1,
        steps=5,
    )
    assert np.isfinite(out.score).all()
