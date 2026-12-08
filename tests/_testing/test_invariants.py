"""
Tests for the shared invariant assertions.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tme._testing.invariants import assert_batching_invariant, assert_trees_close
from tme.core.reducer import MaxState
from tme.core.reducer.aggregation import _Mean


def _state(score, index):
    return MaxState(
        score=jnp.asarray(score, jnp.float32),
        index=jnp.asarray(index, jnp.int32),
        square=_Mean.empty(),
        null=_Mean.empty(),
    )


def test_batching_accepts_rank_agnostic_function():
    xs = jnp.asarray(np.random.default_rng(0).normal(size=(4, 5)))
    assert_batching_invariant(lambda x: jnp.sum(x, axis=-1), (xs,), (0,))


def test_batching_rejects_numpy_conversion():
    xs = jnp.asarray(np.random.default_rng(0).normal(size=(4, 5)))
    with pytest.raises(jax.errors.TracerArrayConversionError):
        assert_batching_invariant(lambda x: jnp.sum(np.asarray(x)), (xs,), (0,))


def test_batching_rejects_trace_time_constants():
    xs = jnp.arange(6.0).reshape(3, 2)
    counter = itertools.count()

    with pytest.raises(AssertionError):
        assert_batching_invariant(lambda x: x + next(counter), (xs,), (0,))


def test_trees_close_compares_indices_exactly():
    assert_trees_close(_state([1.0], [3]), _state([1.0 + 1e-9], [3]))
    with pytest.raises(AssertionError):
        assert_trees_close(_state([1.0], [3]), _state([1.0], [4]))
