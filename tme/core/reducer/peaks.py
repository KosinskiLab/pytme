"""
Reducers that keep individual peaks rather than a score volume.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from collections import namedtuple
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, lax

from ..geometry import Geometry
from ..transform import rotate
from .base import Reducer, cached_factory

__all__ = ["PeakState", "max_filter_peaks", "recursive_masking_peaks"]

_result_type = namedtuple("Result", ("score", "position", "index"))


def _top_k(volume: Array, k: int) -> tuple[Array, Array]:
    """
    ``lax.top_k`` over the flattened ``volume``, searched per leading row first.

    The global winners are among their rows' winners, so the result is the flat
    search's, but XLA's CPU scratch covers one row rather than the whole volume.

    Returns
    -------
    Array, Array
        Scores ``(k,)`` and positions ``(k, ndim)``.
    """
    rows = volume.shape[0] if volume.ndim > 1 else 1
    width = volume.size // rows
    if rows < 2 or width < k:
        score, flat = lax.top_k(volume.reshape(-1), k)
        return score, jnp.stack(jnp.unravel_index(flat, volume.shape), axis=-1)

    # Keep row and column separate to avoid overflowing a global int32 index.
    score, column = lax.top_k(volume.reshape(rows, width), k)
    score, winner = lax.top_k(score.reshape(-1), k)
    row = winner // k
    column = column.reshape(-1)[winner]
    rest = jnp.unravel_index(column, volume.shape[1:])
    return score, jnp.stack((row, *rest), axis=-1)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class PeakState:
    """
    The ``k`` strongest peaks seen so far, ordered by descending score.

    Attributes
    ----------
    score : Array
        Score of each peak, ``(k,)``. ``-inf`` marks an unfilled slot.
    position : Array
        Translation of each peak, ``(k, ndim)``, ``-1`` in an unfilled slot.
    index : Array
        Rotation index attaining each peak, ``(k,)``, ``-1`` in an unfilled slot.
    """

    score: Array
    position: Array
    index: Array


def _peak_mask(scores: Array, lo: Array, hi: Array) -> Array:
    """Voxels a peak may sit on, shaped like ``scores``."""
    return ~jnp.isnan(scores) & (scores >= lo) & (scores <= hi)


def _mark(position: Array, keep: Array, shape: tuple[int, ...]) -> Array:
    """Boolean volume of ``shape``, true at the kept rows of ``position``."""
    # Out of bounds positions are dropped by the scatter.
    position = jnp.where(keep[:, None], position, jnp.asarray(shape, position.dtype))
    index = tuple(position[:, i] for i in range(position.shape[-1]))
    return jnp.zeros(shape, bool).at[index].set(True, mode="drop")


def _merged(
    state: PeakState, score: Array, position: Array, index: Array
) -> tuple[Array, Array, Array]:
    """The peaks held so far followed by the candidates."""
    return (
        jnp.concatenate([state.score, score]),
        jnp.concatenate([state.position, position]),
        jnp.concatenate([state.index, index]),
    )


def _top(score: Array, position: Array, index: Array, k: int) -> PeakState:
    """The ``k`` best rows, packed."""
    keep = jnp.argsort(-score, stable=True)[:k]
    return _pack(score[keep], position[keep], index[keep])


def _box_max(volume: Array, window: tuple, padding: tuple) -> Array:
    """
    Sliding box maximum as separable 1D maxima.

    Parameters
    ----------
    volume : Array
        Array to filter.
    window : tuple of int
        Box edge along each axis.
    padding : tuple of (int, int)
        Voxels of ``-inf`` prepended and appended along each axis.

    Returns
    -------
    Array
        Max-filtered ``volume``.
    """
    for axis, (size, pad) in enumerate(zip(window, padding)):
        if size == 1 and pad == (0, 0):
            continue
        shape = tuple(size if i == axis else 1 for i in range(volume.ndim))
        pads = tuple(pad if i == axis else (0, 0) for i in range(volume.ndim))
        volume = lax.reduce_window(
            volume, -jnp.inf, lax.max, shape, (1,) * volume.ndim, pads
        )
    return volume


def _pack(score: Array, position: Array, index: Array) -> PeakState:
    """Reset position and index of every slot without a peak to ``-1``."""
    real = score > -jnp.inf
    return PeakState(
        score=score,
        position=jnp.where(real[:, None], position, -1).astype(jnp.int32),
        index=jnp.where(real, index, -1).astype(jnp.int32),
    )


def _accumulate(
    state: PeakState, score: Array, position: Array, index: Array, k: int, d: int
) -> PeakState:
    """
    Absorb candidates into ``state``.

    Approximates the distance cutoff by keeping the best candidate per grid cell
    of edge ``d``.

    Parameters
    ----------
    state : PeakState
        Peaks held so far.
    score, position, index : Array
        Candidates, ``(n,)``, ``(n, ndim)`` and ``(n,)``.
    k : int
        Number of peaks retained.
    d : int
        Minimum distance between two peaks, in voxels.

    Returns
    -------
    PeakState
    """
    score, position, index = _merged(state, score, position, index)

    ndim = position.shape[-1]
    cell = jnp.floor_divide(position, d)
    # lexsort reads its last key as primary, so cells group and scores order within.
    order = jnp.lexsort((-score,) + tuple(cell[:, i] for i in range(ndim - 1, -1, -1)))

    cell, score = cell[order], score[order]
    position, index = position[order], index[order]

    first = jnp.concatenate(
        [jnp.ones((1,), bool), jnp.any(cell[1:] != cell[:-1], axis=-1)]
    )
    # Losers become the same empty slot the initial state holds.
    score = jnp.where(first, score, -jnp.inf)
    return _top(score, position, index, k)


def _accept(score: Array, position: Array, d: int) -> Array:
    """
    Candidates accepted by greedy distance suppression.

    Parameters
    ----------
    score, position : Array
        Candidates ordered by descending score, ``(n,)`` and ``(n, ndim)``.
        ``-inf`` marks a candidate that failed the bounds.
    d : int
        Minimum distance between two peaks, in voxels.

    Returns
    -------
    Array
        Boolean, ``(n,)``.
    """
    n, ndim = position.shape

    def step(carry: tuple[Array, Array, Array, Array]):
        accepted, count, keep, i = carry
        candidate = position[i]

        far = jnp.sum(jnp.square(accepted - candidate), axis=-1) >= d * d
        ok = jnp.all(far | (jnp.arange(n) >= count))
        accepted = accepted.at[jnp.where(ok, count, n)].set(candidate, mode="drop")
        return accepted, count + ok, keep.at[i].set(ok), i + 1

    def live(carry: tuple[Array, Array, Array, Array]) -> Array:
        i = carry[3]
        return (i < n) & (score[jnp.minimum(i, n - 1)] > -jnp.inf)

    init = (
        jnp.zeros((n, ndim), position.dtype),
        jnp.int32(0),
        jnp.zeros((n,), bool),
        jnp.int32(0),
    )
    return lax.while_loop(live, step, init)[2]


def _suppress_exact(state: PeakState, d: int) -> PeakState:
    """
    Exact distance suppression.

    Parameters
    ----------
    state : PeakState
        Peaks in any order.
    d : int
        Minimum distance between two peaks, in voxels.

    Returns
    -------
    PeakState
    """
    # absorb leaves states on the host, pooled in arrival order.
    state = jax.tree.map(jnp.asarray, state)
    state = _top(state.score, state.position, state.index, state.score.shape[0])
    keep = _accept(state.score, state.position, d)

    score = jnp.where(keep, state.score, -jnp.inf)
    order = jnp.argsort(-score, stable=True)
    return _pack(score[order], state.position[order], state.index[order])


def _pool(
    state: PeakState, score: Array, position: Array, index: Array, k: int
) -> PeakState:
    """
    Merge candidates into ``state`` unsuppressed, keeping the ``k`` best.

    Suppressing on every merge loses a peak whose suppressor a stronger, later
    candidate removes.

    Parameters
    ----------
    state : PeakState
        Peaks held so far.
    score, position, index : Array
        Candidates, ``(n,)``, ``(n, ndim)`` and ``(n,)``.
    k : int
        Number of candidates retained.

    Returns
    -------
    PeakState
    """
    return _top(*_merged(state, score, position, index), k)


def _shift(box: Array, offset: Array, shape: tuple[int, ...]) -> Array:
    """``box`` read ``shape`` from ``offset`` on, false past its faces."""
    index = [jnp.arange(n) + offset[i] for i, n in enumerate(shape)]
    out = box[jnp.ix_(*(jnp.clip(j, 0, m - 1) for j, m in zip(index, box.shape)))]
    for axis, (j, m) in enumerate(zip(index, box.shape)):
        inside = (j >= 0) & (j < m)
        out = out & inside.reshape((-1,) + (1,) * (len(shape) - axis - 1))
    return out


def _peak_reducer(
    geom: Geometry,
    k: int,
    min_distance: int,
    call_peaks: Callable,
    n_candidates: int,
    min_score: Array | float | None,
    max_score: Array | float | None,
    exact: bool,
) -> Reducer:
    """
    Assemble a peak reducer around one candidate search.

    Parameters
    ----------
    geom : Geometry
        Geometry the scores were computed at.
    k : int
        Number of peaks retained.
    min_distance : int
        Minimum distance between two peaks, in voxels.
    call_peaks : callable
        ``(volume, valid, rotation) -> bool volume`` marking candidate voxels.
    n_candidates : int
        Candidates taken from one volume before distance suppression.
    min_score, max_score : Array or float, optional
        Inclusive score bounds for a peak.
    exact : bool
        Whether ``update`` defers distance suppression to ``finalize``.

    Returns
    -------
    Reducer
    """
    k, d, ndim = int(k), int(min_distance), geom.ndim
    if k <= 0:
        raise ValueError("k has to be positive.")
    if d < 1:
        raise ValueError("min_distance has to be at least 1.")

    shape = geom.target_shape
    n_candidates = min(int(n_candidates), int(np.prod(shape)))

    # The pool holds every candidate one volume offers.
    size = n_candidates if exact else k
    merge = _pool if exact else partial(_accumulate, d=d)

    lo = jnp.asarray(-jnp.inf if min_score is None else min_score)
    hi = jnp.asarray(jnp.inf if max_score is None else max_score)

    def init() -> PeakState:
        return PeakState(
            score=jnp.full((size,), -jnp.inf),
            position=jnp.full((size, ndim), -1, jnp.int32),
            index=jnp.full((size,), -1, jnp.int32),
        )

    def take(state: PeakState, volume: Array, index: Array, rotation: Array):
        valid = _peak_mask(volume, lo, hi)

        # Search sees NaN as -inf, so that one NaN cannot reject real peaks around it.
        finite = jnp.where(jnp.isnan(volume), -jnp.inf, volume)
        found = call_peaks(finite, valid, rotation) & valid
        masked = jnp.where(found, finite, -jnp.inf)

        score, position = _top_k(masked, n_candidates)

        real = score > -jnp.inf
        return merge(
            state,
            score,
            jnp.where(real[:, None], position, -1),
            jnp.where(real, jnp.asarray(index, jnp.int32), -1),
            size,
        )

    def update(
        state: PeakState, scores: Array, rotations: Array | None, base_index: Array
    ) -> PeakState:
        scores = jnp.asarray(scores)
        index = jnp.asarray(base_index, jnp.int32).reshape(-1)
        if rotations is None:
            rotation = jnp.broadcast_to(jnp.eye(ndim), (scores.shape[0], ndim, ndim))
        else:
            rotation = jnp.asarray(rotations)

        state, _ = lax.scan(
            lambda carry, xs: (take(carry, *xs), None),
            state,
            (scores, index, rotation),
        )
        return state

    def finalize(state: PeakState) -> PeakState:
        """The ``k`` best peaks after exact distance suppression."""
        state = _suppress_exact(state, d)
        return _pack(state.score[:k], state.position[:k], state.index[:k])

    def allocate(
        like: PeakState, shape: tuple[int, ...], alloc: Callable | None
    ) -> PeakState:
        return jax.tree.map(np.asarray, init())

    def absorb(
        state: PeakState, chunk: PeakState, origin: tuple[int, ...]
    ) -> PeakState:
        """Pool a chunk's peaks on the target frame. ``finalize`` applies the bounds."""
        real = np.asarray(chunk.score) > -np.inf
        position = np.asarray(chunk.position)[real] + np.asarray(origin, np.int32)
        return PeakState(
            score=np.concatenate([state.score, np.asarray(chunk.score)[real]]),
            position=np.concatenate([state.position, position]),
            index=np.concatenate([state.index, np.asarray(chunk.index)[real]]),
        )

    def result(state: PeakState, rotations: Array) -> tuple:
        state = jax.tree.map(np.asarray, finalize(state))
        return _result_type(state.score, state.position, state.index)

    return Reducer(
        init=init,
        update=update,
        finalize=finalize,
        allocate=allocate,
        absorb=absorb,
        result=result,
    )


@cached_factory
def max_filter_peaks(
    geom: Geometry,
    k: int,
    min_distance: int = 1,
    *,
    min_score: Array | float | None = None,
    max_score: Array | float | None = None,
    exact: bool = False,
) -> Reducer:
    """
    Peaks that are the maximum of their ``min_distance`` wide window.

    Voxels outside the volume count as ``-inf``. Changing ``min_distance``
    recompiles.

    Parameters
    ----------
    geom : Geometry
        Geometry the scores were computed at.
    k : int
        Number of peaks retained.
    min_distance : int, default 1
        Minimum distance between two peaks and window edge, in voxels.
    min_score, max_score : Array or float, optional
        Inclusive score bounds. Unbounded by default.
    exact : bool, default False
        Defer distance suppression to ``finalize``. By default ``update`` keeps the
        best candidate per grid cell.

    Returns
    -------
    Reducer

    Raises
    ------
    ValueError
        If ``k`` is not positive or ``min_distance`` is below 1.
    """
    ndim, d = geom.ndim, int(min_distance)
    window = (d,) * ndim

    # Match scipy centering an even window on voxel to the left.
    padding = tuple((d // 2, (d - 1) // 2) for _ in range(ndim))

    def call_peaks(volume: Array, valid: Array, rotation: Array) -> Array:
        # A map that is only its maximum has no peaks.
        flat = jnp.all(volume == jnp.max(volume))
        return (volume == _box_max(volume, window, padding)) & ~flat

    return _peak_reducer(
        geom,
        k,
        d,
        call_peaks,
        n_candidates=2 * k,
        min_score=min_score,
        max_score=max_score,
        exact=exact,
    )


def recursive_masking_peaks(
    geom: Geometry,
    k: int,
    min_distance: int = 1,
    *,
    mask: Array | None = None,
    rotate_mask: bool = False,
    rotations: Array | None = None,
    rotation_index: Array | None = None,
    candidate_batch: int = 1000,
    min_score: Array | float | None = None,
    max_score: Array | float | None = None,
    exact: bool = False,
) -> Reducer:
    """
    Peaks found by repeatedly taking the maximum and masking around it.

    This factory is not memoised, so build it once per job and reuse it.

    Parameters
    ----------
    geom : Geometry
        Geometry the scores were computed at.
    k : int
        Number of peaks retained.
    min_distance : int, default 1
        Minimum distance between two peaks in voxels, and the edge of the box
        masked around a peak when no ``mask`` is given.
    mask : Array, optional
        Region masked around a peak, in the template frame and of its own shape.
        Values above 0.1 count as inside.
    rotate_mask : bool, default False
        Rotate ``mask`` by the rotation of the volume the peak was found in.
    rotations : Array, optional
        Rotation matrices, ``(n, ndim, ndim)``, indexed by ``rotation_index``.
    rotation_index : Array, optional
        Rotation index at each voxel, shaped like the score volume. Rotates ``mask`` per
        peak. Requires ``rotations`` and ``mask`` and
        excludes ``rotate_mask``.
    candidate_batch : int, default 1000
        Candidates fetched per pass over the volume.
    min_score, max_score : Array or float, optional
        Inclusive score bounds. Unbounded by default.
    exact : bool, default False
        Defer distance suppression to ``finalize``. By default ``update`` keeps the
        best candidate per grid cell.

    Returns
    -------
    Reducer

    Raises
    ------
    ValueError
        On inconsistent ``mask``, ``rotate_mask``, ``rotations`` and
        ``rotation_index``, a non-positive ``candidate_batch``, a non-positive ``k``
        or ``min_distance`` below 1.
    """
    ndim, d, k = geom.ndim, int(min_distance), int(k)
    shape = geom.target_shape

    if mask is None:
        chunk = (d,) * ndim
    else:
        mask = jnp.asarray(mask)
        if mask.ndim != ndim:
            raise ValueError(f"mask has to be {ndim}-dimensional.")
        chunk = mask.shape

    if (rotations is None) != (rotation_index is None):
        raise ValueError("rotations and rotation_index come together.")

    if rotation_index is not None:
        if mask is None:
            raise ValueError("rotation_index needs a mask to turn.")
        if rotate_mask:
            raise ValueError(
                "rotate_mask and rotation_index are two sources for one rotation."
            )
        rotations = jnp.asarray(rotations)
        rotation_index = jnp.asarray(rotation_index)
        if rotations.shape[1:] != (ndim, ndim):
            raise ValueError(f"rotations has to be (n, {ndim}, {ndim}).")
        if rotation_index.shape != shape:
            raise ValueError(f"rotation_index has to be shaped {shape}.")

    batch = min(int(candidate_batch), k, int(np.prod(shape)))
    if batch < 1:
        raise ValueError("candidate_batch has to be positive.")

    # A box reaching past a face is moved inside and its mask shifted to match.
    window = tuple(min(b, n) for b, n in zip(chunk, shape))
    left = jnp.asarray([b // 2 for b in chunk], jnp.int32)
    last = jnp.asarray(shape, jnp.int32) - jnp.asarray(window, jnp.int32)

    def call_peaks(volume: Array, valid: Array, rotation: Array) -> Array:
        working = jnp.where(valid, volume, -jnp.inf)

        if mask is None:
            claimed = jnp.ones(chunk, bool)
        elif rotate_mask:
            claimed = rotate(mask, rotation, order=1, prefilter=False) > 0.1
        else:
            claimed = mask > 0.1

        def claimed_at(position: Array) -> Array:
            turn = rotations[rotation_index[tuple(position)]]
            return rotate(mask, turn, order=1, prefilter=False) > 0.1

        def body(carry: tuple[Array, Array, Array, Array]):
            working, found, count, _ = carry
            score, position = _top_k(working, batch)

            def at(i: Array) -> Array:
                return position[jnp.minimum(i, batch - 1)]

            def take(state: tuple[Array, Array, Array, Array]):
                working, found, count, i = state

                # Skip candidates claimed since the batch was fetched.
                i = lax.while_loop(
                    lambda i: (i < batch) & (working[tuple(at(i))] == -jnp.inf),
                    lambda i: i + 1,
                    i,
                )
                live, here = i < batch, at(i)

                claims = claimed
                if rotation_index is not None:
                    claims = claimed_at(here)

                corner = here - left
                start = jnp.clip(corner, 0, last)
                claims = _shift(claims, start - corner, window)

                start = [start[j] for j in range(ndim)]
                region = lax.dynamic_slice(working, start, window)
                working = lax.dynamic_update_slice(
                    working, jnp.where(claims & live, -jnp.inf, region), start
                )
                found = found.at[jnp.where(live, count, k)].set(here, mode="drop")
                return working, found, count + live, i + 1

            working, found, count, _ = lax.while_loop(
                lambda state: (state[3] < batch) & (state[2] < k),
                take,
                (working, found, count, jnp.int32(0)),
            )
            return working, found, count, score[0] > -jnp.inf

        def cond(carry: tuple[Array, Array, Array, Array]):
            return carry[3] & (carry[2] < k)

        empty = jnp.zeros((k, ndim), jnp.int32)
        init = (working, empty, jnp.int32(0), jnp.asarray(True))
        _, found, count, _ = lax.while_loop(cond, body, init)

        return _mark(found, jnp.arange(k) < count, shape)

    return _peak_reducer(
        geom,
        k,
        d,
        call_peaks,
        n_candidates=k,
        min_score=min_score,
        max_score=max_score,
        exact=exact,
    )
