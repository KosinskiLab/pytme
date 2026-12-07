"""
Tests for when the matching program retraces.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from tme._testing.fixtures import planted_target
from tme._testing.traces import count_traces
from tme.core.geometry import Geometry
from tme.core.match import match_single
from tme.core.reducer import max_filter_peaks, max_over_rotations
from tme.core.registry import SCORES

ORDER = 1
ROTATION_BATCH = 1


def _rotations(n: int, seed: int = 0):
    return jnp.asarray(Rotation.random(n, random_state=seed).as_matrix(), jnp.float32)


def _job(edge: int = 24, box: int = 8, seed: int = 4):
    target, template, _ = planted_target((edge,) * 3, box, seed=seed)
    geom = Geometry.build(target.shape, template.shape)
    args = (
        jnp.asarray(target),
        jnp.asarray(template),
        jnp.ones(template.shape, jnp.float32),
        _rotations(4),
        None,
    )
    kwargs = dict(
        ms=SCORES["FLCSphericalMask"],
        reducer=max_over_rotations(geom),
        geom=geom,
        interp_order=ORDER,
        rotation_batch=ROTATION_BATCH,
    )
    return args, kwargs


def test_repeated_same_shape_traces_once():
    args, kwargs = _job()
    rng = np.random.default_rng(0)

    with count_traces(match_single) as counter:
        for _ in range(10):
            # New values every call expose a cache keyed on the buffer.
            target = jnp.asarray(rng.normal(size=args[0].shape), jnp.float32)
            match_single(target, *args[1:], **kwargs)

    assert counter.n == 1, f"retraced {counter.n} times on identical shapes"


def test_peak_score_bound_changes_do_not_retrace():
    args, kwargs = _job()
    geom = kwargs["geom"]
    rest = {k: v for k, v in kwargs.items() if k != "reducer"}

    @jax.jit
    def run(target, template, mask, rotations, min_score):
        reducer = max_filter_peaks(geom, 8, 3, min_score=min_score)
        return match_single(
            target, template, mask, rotations, None, reducer=reducer, **rest
        )

    with count_traces(run) as counter:
        for bound in (0.0, 0.1, 0.2):
            run(*args[:4], jnp.asarray(bound))

    assert counter.n == 1, "a score bound has to stay a traced leaf"


def test_two_shapes_trace_twice():
    small_args, small_kwargs = _job(edge=24)
    big_args, big_kwargs = _job(edge=32)

    with count_traces(match_single) as counter:
        match_single(*small_args, **small_kwargs)
        match_single(*big_args, **big_kwargs)

    assert counter.n == 2


def test_target_mask_traces_separate_program():
    args, kwargs = _job()
    mask = jnp.ones(args[0].shape, jnp.float32)

    with count_traces(match_single) as counter:
        match_single(*args, **kwargs)
        match_single(*args, target_mask=mask, **kwargs)
        match_single(*args, target_mask=2.0 * mask, **kwargs)

    assert counter.n == 2


def test_rebuilt_reducer_reuses_trace():
    args, kwargs = _job()
    geom = kwargs["geom"]

    with count_traces(match_single) as counter:
        for _ in range(3):
            reducer = max_over_rotations(geom)
            match_single(*args, **{**kwargs, "reducer": reducer})

    assert counter.n == 1, "the reducer factories have to be memoised"


def test_count_traces_requires_jit():
    with pytest.raises(TypeError):
        with count_traces(lambda x: x):
            pass


def test_count_traces_clears_retained_function_cache(monkeypatch):
    program = jax.jit(lambda value: value + 1)
    program(0)
    assert program._cache_size() == 1
    monkeypatch.setattr(jax, "clear_caches", lambda: None)
    retained = SimpleNamespace(
        clear_cache=program.clear_cache, _cache_size=lambda: 20 + program._cache_size()
    )

    with count_traces(retained) as counter:
        assert counter.n == 0
        program(1)

    assert counter.n == 1


def test_trace_count_freezes_on_exit():
    args, kwargs = _job()

    with count_traces(match_single) as counter:
        match_single(*args, **kwargs)
    assert counter.n == 1

    match_single(*_job(edge=32)[0], **_job(edge=32)[1])
    assert counter.n == 1
