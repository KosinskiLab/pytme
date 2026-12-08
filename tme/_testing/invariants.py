"""
Invariants the core is expected to obey.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from collections.abc import Callable, Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt

__all__ = [
    "assert_asymmetric_under_reversal",
    "assert_batching_invariant",
    "assert_trees_close",
    "asymmetry",
]


def assert_asymmetric_under_reversal(
    volume: npt.ArrayLike, minimum: float = 1e-2
) -> None:
    """
    Assert a volume differs detectably from its own point reflection.

    Parameters
    ----------
    volume : array_like
        Density to check.
    minimum : float
        Smallest acceptable ``1 - correlation`` with the reflection.
    """
    deficit = asymmetry(volume)
    assert deficit > minimum, f"{deficit:.2e} of asymmetry, wanted {minimum:.2e}"
    return None


def asymmetry(volume: npt.ArrayLike) -> float:
    """``1 - correlation`` of a volume with its point reflection about ``shape // 2``."""
    volume = np.asarray(volume, dtype=np.float64)
    flipped = volume[(slice(None, None, -1),) * volume.ndim]
    flipped = np.roll(flipped, [1 - n % 2 for n in volume.shape], range(volume.ndim))
    a = volume.ravel() - volume.mean()
    b = flipped.ravel() - flipped.mean()
    return 1.0 - float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def assert_trees_close(
    got: Any, expected: Any, rtol: float = 1e-6, atol: float = 0.0
) -> None:
    """
    Assert two pytrees have the same structure and numerically equal leaves.

    Parameters
    ----------
    got, expected : Any
        Pytrees of arrays.
    rtol, atol : float
        Tolerances for floating point leaves. Integer and bool leaves must match.
    """
    got_leaves, got_def = jax.tree.flatten(got)
    expected_leaves, expected_def = jax.tree.flatten(expected)
    assert got_def == expected_def, f"{got_def} != {expected_def}"

    for i, (a, b) in enumerate(zip(got_leaves, expected_leaves)):
        a, b = np.asarray(a), np.asarray(b)
        assert a.shape == b.shape, f"leaf {i}: {a.shape} != {b.shape}"
        if np.issubdtype(a.dtype, np.integer) or np.issubdtype(a.dtype, np.bool_):
            assert np.array_equal(a, b), (
                f"leaf {i}: {np.sum(a != b)} of {a.size} differ"
            )
            continue
        assert np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True), (
            f"leaf {i}: max deviation {np.max(np.abs(a - b)):.3e}"
        )
    return None


def _take(tree: Any, axis: int | None, index: int):
    """Slice every leaf of ``tree`` at ``index`` along ``axis``, or pass it through."""
    if axis is None:
        return tree
    return jax.tree.map(lambda x: jnp.take(x, index, axis=axis), tree)


def assert_batching_invariant(
    fn: Callable, args: Sequence, in_axes: Sequence, **kwargs
) -> None:
    """
    Assert ``fn`` batches and jits without changing what it computes.

    Parameters
    ----------
    fn : callable
        Function of the positional arguments in ``args``.
    args : sequence
        Positional arguments, batched along ``in_axes``.
    in_axes : sequence
        One entry per argument, an integer axis or None.
    **kwargs : dict
        Tolerances forwarded to :func:`assert_trees_close`.

    Raises
    ------
    ValueError
        If no argument is batched or batch sizes differ.
    """
    args, in_axes = tuple(args), tuple(in_axes)
    mapped = [i for i, axis in enumerate(in_axes) if axis is not None]
    if not mapped:
        raise ValueError("At least one argument has to be batched.")

    sizes = {int(jax.tree.leaves(args[i])[0].shape[in_axes[i]]) for i in mapped}
    if len(sizes) != 1:
        raise ValueError(f"Inconsistent batch sizes {sorted(sizes)}.")
    size = sizes.pop()

    looped = [
        fn(*[_take(arg, axis, i) for arg, axis in zip(args, in_axes)])
        for i in range(size)
    ]
    stacked = jax.tree.map(lambda *xs: jnp.stack(xs), *looped)
    assert_trees_close(jax.vmap(fn, in_axes=in_axes)(*args), stacked, **kwargs)

    single = [_take(arg, axis, 0) for arg, axis in zip(args, in_axes)]
    assert_trees_close(jax.jit(fn)(*single), fn(*single), **kwargs)
    return None
