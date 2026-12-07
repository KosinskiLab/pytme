"""
Reducers that aggregate a score volume over rotations or translations.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from collections import namedtuple
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ...mask import elliptical_mask
from ...utils import usable_cores
from ..geometry import Geometry
from ..types import Poses
from .base import Reducer, cached_factory

__all__ = [
    "MaxState",
    "RotationMaxState",
    "constrained",
    "max_over_rotations",
    "max_over_translations",
]

_result_type = namedtuple(
    "Result", ("scores", "rotation_index", "rotations", "mean_square")
)
_rotation_max_result_type = namedtuple("Result", ("score", "mean_square"))


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class _Mean:
    """
    Running mean kept as a sum and the number of samples in it.

    Attributes
    ----------
    total : Array
        Sum of the samples, scalar.
    count : Array
        Number of samples, scalar.
    """

    total: Array
    count: Array

    @classmethod
    def empty(cls) -> "_Mean":
        """A mean of nothing, on device."""
        return cls(total=jnp.zeros(()), count=jnp.zeros(()))

    def add(self, samples: Array) -> "_Mean":
        """Absorb every element of ``samples``."""
        # Float to avoid int32 overflow.
        total, count = self.total + jnp.sum(samples), self.count + float(samples.size)
        return _Mean(total=total, count=count)

    def __add__(self, other: "_Mean") -> "_Mean":
        return _Mean(total=self.total + other.total, count=self.count + other.count)

    @property
    def value(self) -> float:
        """The mean, zero for a mean of nothing."""
        return float(self.total) / max(float(self.count), 1.0)


def _host_mean(mean: _Mean | None = None) -> _Mean:
    """``mean`` on the host in float64, an empty one if None."""
    if mean is None:
        return _Mean(total=np.zeros(()), count=np.zeros(()))
    return jax.tree.map(lambda x: np.asarray(x, np.float64), mean)


def _merge_max(
    held_score: np.ndarray, held_index: np.ndarray, score: np.ndarray, index: np.ndarray
) -> None:
    """Keep the higher score and its index, in place."""
    workers = usable_cores()
    step = max(1, -(-len(held_score) // workers))

    def slab(start: int) -> None:
        part = slice(start, start + step)
        take = score[part] > held_score[part]
        np.copyto(held_index[part], index[part], where=take)
        np.copyto(held_score[part], score[part], where=take)

    # NumPy loops are single threaded but release the GIL.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(slab, range(0, len(held_score), step)))


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class MaxState:
    """
    Running maximum over rotations.

    Attributes
    ----------
    score : Array
        Highest score seen at each translation.
    index : Array
        Rotation index attaining ``score``, ``-1`` where nothing was absorbed.
    square : _Mean
        Squared scores of every rotation at every translation.
    null : _Mean
        Background subtracted from ``score``.
    """

    score: Array
    index: Array
    square: _Mean
    null: _Mean


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class RotationMaxState:
    """
    Running maximum over translations, one entry per rotation.

    Attributes
    ----------
    score : Array
        Highest score any translation reached for each rotation, ``(n_rotations,)``.
    square : _Mean
        Squared scores of every rotation at every translation.
    """

    score: Array
    square: _Mean


def _correct_background(state: MaxState, null: Array) -> MaxState:
    """
    Subtract the background maximum from a reduced score state.

    Parameters
    ----------
    state : MaxState
        Reduced score state.
    null : Array
        Maximum over rotations of the null at each translation.

    Returns
    -------
    MaxState
        ``state`` with corrected scores and the subtracted background tallied.
    """
    return replace(state, score=state.score - null, null=state.null.add(null))


@cached_factory
def max_over_rotations(geom: Geometry) -> Reducer:
    """
    Running maximum over rotations and the index attaining it.

    Equal scores keep the first rotation seen. When merging chunks, the first
    result to arrive wins ties.

    Parameters
    ----------
    geom : Geometry
        Geometry the scores were computed at.

    Returns
    -------
    Reducer
    """
    crop_shape = geom.target_shape

    def init() -> MaxState:
        return MaxState(
            score=jnp.full(crop_shape, -jnp.inf),
            index=jnp.full(crop_shape, -1, jnp.int32),
            square=_Mean.empty(),
            null=_Mean.empty(),
        )

    def _pick(
        score_a: Array, index_a: Array, score_b: Array, index_b: Array
    ) -> tuple[Array, Array]:
        take = score_b > score_a
        return (
            jnp.where(take, score_b, score_a),
            jnp.where(take, index_b, index_a).astype(jnp.int32),
        )

    def update(
        state: MaxState,
        scores: Array,
        rotations: Array | None,
        base_index: Array,
        scale: Array | None = None,
    ) -> MaxState:
        ids = jnp.asarray(base_index, jnp.int32)

        # Folding per rotation lets XLA read and write the state once per batch.
        for k in range(scores.shape[0]):
            score, index = _pick(state.score, state.index, scores[k], ids[k])
            scaled = scores[k] if scale is None else scores[k] * scale
            square = state.square.add(jnp.square(scaled))
            state = replace(state, score=score, index=index, square=square)
        return state

    def finalize(
        state: MaxState, scale: Array | None = None, null: Array | None = None
    ) -> MaxState:
        if scale is not None:
            state = replace(state, score=state.score * scale)
        if null is not None:
            state = _correct_background(state, null)
        return state

    def allocate(like: MaxState, shape: tuple[int, ...], alloc: Callable) -> MaxState:
        """Unreached voxels hold score ``-inf`` and rotation index ``-1``."""
        return MaxState(
            score=alloc("scores", shape, like.score.dtype, -np.inf),
            index=alloc("rotation_index", shape, like.index.dtype, -1),
            square=_host_mean(),
            null=_host_mean(),
        )

    def result(state: MaxState, rotations: Array) -> tuple:
        """Return the score map, rotation lookup, and mean squared score."""
        if float(state.null.count) > 0:
            mean = state.null.value
            # One chunk at a time (compressed h5 file sink).
            step = (getattr(state.score, "chunks", None) or (16,))[0]

            # Added after all chunks complete so mean equals that of the unsplit run.
            for start in range(0, state.score.shape[0], step):
                state.score[start : start + step] += mean

        return _result_type(
            scores=state.score,
            rotation_index=state.index,
            rotations=np.asarray(rotations),
            mean_square=state.square.value,
        )

    def absorb(state: MaxState, chunk: MaxState, origin: tuple[int, ...]) -> MaxState:
        region = tuple(slice(s, s + n) for s, n in zip(origin, chunk.score.shape))
        score, index = np.asarray(chunk.score), np.asarray(chunk.index)

        # Sinks other than numpy return copies, so write them back.
        held_score, held_index = state.score[region], state.index[region]
        _merge_max(held_score, held_index, score, index)
        if not isinstance(state.score, np.ndarray):
            state.score[region] = held_score
            state.index[region] = held_index

        return MaxState(
            score=state.score,
            index=state.index,
            square=state.square + _host_mean(chunk.square),
            null=state.null + _host_mean(chunk.null),
        )

    return Reducer(
        init=init,
        update=update,
        finalize=finalize,
        allocate=allocate,
        absorb=absorb,
        result=result,
        pointwise=True,
    )


@cached_factory
def max_over_translations(geom: Geometry, n_rotations: int) -> Reducer:
    """
    Highest score each rotation reached anywhere.

    The state is ``(n_rotations,)``, so the translation attaining the maximum is not
    recovered. Does not support a background correction.

    Parameters
    ----------
    geom : Geometry
        Geometry the scores were computed at.
    n_rotations : int
        Size of the rotation table ``base_index`` indexes into.

    Returns
    -------
    Reducer
    """
    n_rotations = int(n_rotations)
    axes = tuple(range(1, geom.ndim + 1))

    def init() -> RotationMaxState:
        return RotationMaxState(
            score=jnp.full((n_rotations,), -jnp.inf), square=_Mean.empty()
        )

    def update(
        state: RotationMaxState,
        scores: Array,
        rotations: Array | None,
        base_index: Array,
    ) -> RotationMaxState:
        # Scatter-max, so a repeated or padded index cannot overwrite an earlier one.
        score = state.score.at[jnp.asarray(base_index, jnp.int32)].max(
            jnp.max(scores, axis=axes), mode="drop"
        )
        return RotationMaxState(
            score=score, square=state.square.add(jnp.square(scores))
        )

    def finalize(state: RotationMaxState) -> RotationMaxState:
        return state

    def allocate(
        like: RotationMaxState, shape: tuple[int, ...], alloc: Callable | None
    ) -> RotationMaxState:
        return RotationMaxState(
            score=np.full((n_rotations,), -np.inf), square=_host_mean()
        )

    def absorb(
        state: RotationMaxState, chunk: RotationMaxState, origin: tuple[int, ...]
    ) -> RotationMaxState:
        return RotationMaxState(
            score=np.maximum(state.score, chunk.score),
            square=state.square + _host_mean(chunk.square),
        )

    def result(state: RotationMaxState, rotations: Array) -> tuple:
        return _rotation_max_result_type(state.score, state.square.value)

    return Reducer(
        init=init,
        update=update,
        finalize=finalize,
        allocate=allocate,
        absorb=absorb,
        result=result,
    )


def _non_positive(value: Array | float) -> bool:
    """Whether ``value`` is concrete and at most zero."""
    try:
        return float(value) <= 0.0
    except (TypeError, ValueError):
        return False


def _unit_reference(reference: tuple[float, ...] | None, ndim: int) -> Array:
    """Normalised template axis the cone is measured about."""
    if reference is None:
        reference = np.eye(ndim)[-1]

    reference = np.asarray(reference, np.float64).reshape(-1)
    if reference.size != ndim:
        raise ValueError(f"reference has to have {ndim} components.")

    norm = float(np.linalg.norm(reference))
    if norm < 1e-3:
        raise ValueError("reference has to be non zero (got norm < 1e-3).")
    return jnp.asarray(reference / norm)


def _acceptance_stamp(
    semi_axes: np.ndarray, extend: int, rotation: np.ndarray | None = None
) -> np.ndarray:
    """Voxels of a ``(2 * extend + 1) ** ndim`` chunk inside the ellipsoid."""
    ndim = semi_axes.size
    return (
        elliptical_mask(
            shape=(2 * extend + 1,) * ndim,
            radius=semi_axes,
            center=(extend,) * ndim,
            rotation=rotation,
        )
        > 0
    )


def _seeds_in_frame(
    seeds: Poses, geom: Geometry, origin: tuple[int, ...] | None, extend: int
) -> tuple[np.ndarray, np.ndarray]:
    """Seeds whose neighborhoods can intersect the score frame, in local coordinates."""
    translation = np.rint(np.asarray(seeds.translation)).astype(np.int32)
    if origin is not None:
        translation = translation - np.asarray(origin, np.int32)

    extent = np.asarray(geom.target_shape, np.int32)
    valid = np.all((translation >= -extend) & (translation < extent + extend), axis=-1)
    return translation[valid], np.asarray(seeds.rotation, np.float64)[valid]


def _stamp_extend(radius: float | tuple[float, ...] | None) -> int:
    """Half width of the offset chunk an acceptance ``radius`` needs."""
    return 0 if radius is None else max(int(np.ceil(np.max(radius))), 0)


def _offset_stamps(
    radius: float | tuple[float, ...] | None,
    ndim: int,
    rotation: np.ndarray,
    extend: int,
) -> np.ndarray:
    """
    Accepted offsets around each seed, over a chunk of half width ``extend``.

    Without a radius only the seed voxel is accepted. An isotropic radius yields one
    stamp for all seeds, an anisotropic one a stamp per seed rotation.
    """
    if radius is None:
        return np.ones((1,) * ndim, bool)

    semi_axes = np.broadcast_to(np.asarray(radius, np.float64).reshape(-1), (ndim,))
    if np.all(semi_axes == semi_axes[0]):
        return _acceptance_stamp(semi_axes, extend)

    stamps = np.empty((len(rotation),) + (2 * extend + 1,) * ndim, bool)
    for i in range(len(rotation)):
        stamps[i] = _acceptance_stamp(semi_axes, extend, rotation[i])
    return stamps


def _stamp_indices(
    position: np.ndarray, extend: int, shape: tuple[int, ...]
) -> tuple[Array, ...]:
    """Stamp indices, with positions outside the chunk marked for dropping."""
    n_seeds, ndim = position.shape
    offsets = np.arange(-extend, extend + 1)
    indices = []
    for axis, size in enumerate(shape):
        index = position[:, axis, None] + offsets
        # Negative indices would wrap even with scatter's mode="drop".
        index = np.where((index >= 0) & (index < size), index, size)
        index_shape = (n_seeds,) + tuple(
            len(offsets) if k == axis else 1 for k in range(ndim)
        )
        indices.append(jnp.asarray(index.reshape(index_shape), jnp.int32))
    return tuple(indices)


def _cone_bounds(
    cone_angle: Array | float, cone_offset: Array | float | None
) -> tuple[Array, Array]:
    """
    Lower and upper bound on the cosine between a seed's axis and a rotation's.

    An offset turns the cone into an annulus that excludes the seed axis. Without
    one the upper bound is ``inf``.
    """
    angle = jnp.asarray(cone_angle, float)
    if cone_offset is None or _non_positive(cone_offset):
        return jnp.cos(jnp.deg2rad(angle)), jnp.inf

    # cos is decreasing, so the wider of the two angles gives the lower bound.
    offset = jnp.asarray(cone_offset, float)
    return (
        jnp.cos(jnp.deg2rad(angle + offset)),
        jnp.cos(jnp.deg2rad(jnp.maximum(offset - angle, 0.0))),
    )


def constrained(
    geom: Geometry,
    seeds: Poses,
    radius: float | tuple[float, ...] | None = None,
    cone_angle: float | None = None,
    *,
    cone_offset: float | None = None,
    reference: tuple[float, ...] | None = None,
    unique_positions: bool = False,
    origin: tuple[int, ...] | None = None,
) -> Reducer:
    r"""
    :func:`~tme.core.reducer.aggregation.max_over_rotations` restricted to the neighbourhood of a set of seeds.

    A translation ``x`` is scored for rotation ``R`` if some seed at ``p`` with
    orientation ``S`` satisfies

    .. math::

        \lVert \mathrm{diag}(r)^{-1} S (x - p) \rVert \le 1, \qquad
        \cos(\alpha + \beta) \le (S^\top z) \cdot (R^\top z)
        \le \cos(\max(\beta - \alpha, 0)),

    with ``r = radius``, ``alpha = cone_angle``, ``beta = cone_offset`` (0 when
    omitted) and ``z = reference``. ``square`` accumulates the unmasked scores.

    This factory is not memoised, so build it once per job and reuse it.

    Parameters
    ----------
    geom : Geometry
        Score chunk geometry.
    seeds : Poses
        Seed poses with translations in target voxels. Neighborhoods are
        clipped to the chunk.
    radius : float or tuple of float, optional
        Search ellipsoid semi-axes in voxels, shared or per axis. Defaults to
        the seed voxel only.
    cone_angle : float, optional
        Cone half-width in degrees, shared by all seeds. Omit for unrestricted
        orientations.
    cone_offset : float, optional
        Center of the angular band in degrees, shared by all seeds. Defaults
        to zero. Requires ``cone_angle`` when set.
    reference : tuple of float, optional
        Template axis for the cone. Defaults to the last basis vector.
    unique_positions : bool, default False
        Fast path for distinct seed voxels. Requires ``radius=None``.
    origin : tuple of int, optional
        Chunk origin in the seed frame. Defaults to zero and is set per chunk
        by :func:`~tme.runtime.match.run`.

    Returns
    -------
    Reducer

    Raises
    ------
    ValueError
        If ``unique_positions`` is set with a ``radius``, if ``cone_offset`` is given
        without ``cone_angle``, or if ``reference`` is malformed.
    """
    inner = max_over_rotations(geom)
    ndim, shape = geom.ndim, geom.target_shape
    reference = _unit_reference(reference, ndim)

    if unique_positions and radius is not None:
        raise ValueError("unique_positions is only valid without a radius.")

    if cone_angle is None and cone_offset is not None:
        raise ValueError("cone_offset needs a cone_angle to offset.")

    extend = _stamp_extend(radius)
    position, rotation = _seeds_in_frame(seeds, geom, origin, extend)
    offset_ok = _offset_stamps(radius, ndim, rotation, extend)
    offset_ok = jnp.asarray(offset_ok)
    stamp = _stamp_indices(position, extend, shape)
    n_seeds = position.shape[0]
    accepted_by_all = jnp.ones(n_seeds, bool)

    def _stamped(accepted: Array) -> Array:
        """Translations reached by any accepted seed."""
        accepted = accepted.reshape((n_seeds,) + (1,) * ndim)
        if unique_positions:
            return jnp.zeros(shape, bool).at[stamp].set(accepted, mode="drop")

        within = accepted & offset_ok
        # XLA has no scatter-max for bool, and add would need a known overlap count.
        return (
            jnp.zeros(shape, jnp.int8)
            .at[stamp]
            .max(within.astype(jnp.int8), mode="drop")
            > 0
        )

    if cone_angle is None:

        def _masks(rotations: Array) -> Array:
            """Translations each rotation may score at, one row per rotation."""
            return _stamped(accepted_by_all)[None]

    else:
        cos_lo, cos_hi = _cone_bounds(cone_angle, cone_offset)
        seed_axes = jnp.asarray(rotation, float).transpose(0, 2, 1) @ reference

        def _masks(rotations: Array) -> Array:
            """Translations each rotation may score at, one row per rotation."""

            def one(candidate_rotation: Array) -> Array:
                aligned = seed_axes @ (candidate_rotation.T @ reference)
                return _stamped((aligned >= cos_lo) & (aligned <= cos_hi))

            return jax.vmap(one)(rotations)

    def update(
        state: MaxState,
        scores: Array,
        rotations: Array,
        base_index: Array,
        scale: Array | None = None,
    ):
        mask = _masks(rotations)
        merged = inner.update(
            state, jnp.where(mask, scores, -jnp.inf), rotations, base_index
        )
        scaled = scores if scale is None else scores * scale
        return replace(merged, square=state.square.add(jnp.square(scaled)))

    return inner._replace(update=update)
