"""
Stream a target through the matching kernel.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import inspect
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

import jax
import numpy as np
from jax import Array

from ..core.match import build
from ..core.reducer import max_over_rotations
from ..core.reducer.base import Reducer, ReducerFactory, State
from ..core.scores import Score
from ..core.types import Poses
from ..filters.apply import evaluate_filter
from ..filters.cache import construction_cache
from ..filters.compose import Compose
from .plan import PoseChunk, TargetChunk, TargetPlan, plan_target, pose_slices
from .reader import BoxReader, read_box
from .shard import Replicated, place, resolve_devices, stream
from .sink import Allocator, ram_sink

__all__ = ["run"]


def _float32(array: Array | np.ndarray) -> Array | np.ndarray:
    """Match the target reader's dtype, keeping device arrays on device."""
    if isinstance(array, Array):
        return array.astype(np.float32, copy=False)
    return np.asarray(array, dtype=np.float32)


def _read(
    reader: BoxReader,
    chunk: TargetChunk,
    context: tuple[tuple[int, ...], tuple[int, ...]],
    invert_target: bool = False,
):
    """Read a chunk and its ``context``, padding symmetrically at the target edge."""
    low, high = context
    origin = tuple(s - a for s, a in zip(chunk.start, low))
    shape = tuple(n + a + b for n, a, b in zip(chunk.shape, low, high))
    data, _ = read_box(reader, origin, shape, edge="symmetric")
    return -data if invert_target else data


def _needs_origin(reducer: ReducerFactory) -> bool:
    """Whether a factory takes the chunk ``origin`` and is rebuilt per chunk."""
    try:
        return "origin" in inspect.signature(reducer).parameters
    except (TypeError, ValueError):
        return False


@dataclass(frozen=True, slots=True)
class _Dispatch:
    """One dispatch: a chunk, the rotations it is scored over, and what scores it."""

    target_chunk: TargetChunk
    reducer: Reducer
    fn: Callable
    rotations: Array
    rotation_chunk: PoseChunk
    target_filter: Callable[[jax.Device | None], Array | None]
    template_filter: Callable[[], Array | None]


class _CurrentPerDevice:
    """One value per device, rebuilt when its key changes."""

    def __init__(self, build: Callable):
        self._build = build
        self.held: dict[int, tuple[Any, Any]] = {}

    def __call__(self, key: Any, device: jax.Device | None) -> Any:
        # Dispatches come grouped by bucket, so a device never returns to an old key.
        held = self.held.get(id(device))
        if held is None or held[0] != key:
            self.held[id(device)] = (key, self._build(key, device))
        return self.held[id(device)][1]


def _dispatches(
    plan: TargetPlan,
    reducer: ReducerFactory,
    ms: Score,
    interp_order: int,
    rotations: Array,
    groups: tuple[PoseChunk, ...],
    target_filter: Compose | None = None,
    template_filter: Compose | None = None,
) -> tuple[_Dispatch, ...]:
    """Every dispatch the run makes, in order."""
    per_chunk = _needs_origin(reducer)
    target_on = _CurrentPerDevice(
        lambda geom, device: place(
            evaluate_filter(target_filter, geom.fast_shape), device
        )
    )

    if len(groups) == 1:
        sliced = [(rotations, groups[0])]
    else:
        sliced = [(rotations[c.slice], c) for c in groups]

    out = []
    for geom, chunks in plan.buckets.items():
        shared = None if per_chunk else reducer(geom)
        tgt = partial(target_on, geom)

        for target_chunk in chunks:
            chunk_reducer = shared
            if chunk_reducer is None:
                chunk_reducer = reducer(geom, origin=target_chunk.start)

            fn = build(
                ms,
                chunk_reducer,
                geom,
                interp_order,
                rotation_batch=plan.rotation_batch,
            )
            tmpl = partial(
                evaluate_filter,
                template_filter,
                plan.template_shape,
                centered_position=target_chunk.centered_position(plan.target_shape),
            )
            out.extend(
                _Dispatch(
                    target_chunk, chunk_reducer, fn, part, rotation_chunk, tgt, tmpl
                )
                for part, rotation_chunk in sliced
            )
    return tuple(out)


def _prepare(
    dispatch: _Dispatch,
    reader: BoxReader,
    target_mask: BoxReader | None,
    context: tuple[tuple[int, ...], tuple[int, ...]],
    invert_target: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Read the chunk and its mask, on the stream's prepare thread."""
    block = _read(reader, dispatch.target_chunk, context, invert_target=invert_target)
    mask = (
        None
        if target_mask is None
        else _read(target_mask, dispatch.target_chunk, context)
    )
    return block, mask


def _launch(
    dispatch: _Dispatch,
    device: jax.Device | None,
    prepared: tuple[np.ndarray, np.ndarray | None],
    shared: Replicated,
):
    """Dispatch one prepared chunk and return without waiting for it."""
    held = shared(device)
    block, mask = prepared

    # The template filter is not cached, since it may depend on the chunk position.
    with jax.default_device(device), construction_cache():
        template_filter = place(dispatch.template_filter(), device)
        target_filter = dispatch.target_filter(device)

    common = {
        "template_filter": template_filter,
        "target_mask": None if mask is None else place(mask, device),
        "target_filter": target_filter,
        "rotation_offset": place(np.int32(dispatch.rotation_chunk.start), device),
    }
    return dispatch.fn(
        place(block, device),
        held["template"],
        held["mask"],
        place(dispatch.rotations, device),
        background=held["background"],
        **common,
    )


def run(
    target: BoxReader,
    template: Array,
    mask: Array | None,
    rotations: Array,
    plan: TargetPlan | None = None,
    *,
    devices: bool | int | str | Sequence[jax.Device] | None = None,
    ms: Score,
    reducer: ReducerFactory = max_over_rotations,
    interp_order: int = 3,
    template_filter: Compose | None = None,
    target_filter: Compose | None = None,
    target_mask: BoxReader | None = None,
    background: Array | None = None,
    invert_target: bool = False,
    out: Allocator | None = None,
) -> State:
    """
    Score every chunk of ``plan`` and fold the results onto the target frame.

    Parameters
    ----------
    target : BoxReader
        Target, read a chunk at a time through.
    template : Array
        Template of shape ``plan.template_shape``. Densities and masks are
        scored as float32.
    mask : Array, optional
        Template mask, shaped like ``template``.
    rotations : Array
        Rotation matrices of shape ``(n, ndim, ndim)``.
    plan : TargetPlan, optional
        Output of :func:`~tme.runtime.plan.plan_target`. Defaults to
        ``plan_target(..., budget=None, pad_target=True)`` over the devices in
        ``devices``, which scores the padded target whole and splits only the
        rotations. With ``background``
        the rotations stay whole and one device is used.
    devices : bool or int or str or sequence, optional
        Devices to spread the work over, see :func:`~tme.runtime.shard.resolve_devices`.
        ``True`` uses every device and ``None`` one local worker. At most
        ``plan.max_workers``, fewer queue the same chunks.
    ms : Score
        Score declaration.
    reducer : ReducerFactory, default max_over_rotations
        Factory taking the bucket's ``Geometry``, optionally with the chunk's
        ``origin``.
    interp_order : int, default 3
        Spline order each rotated template is sampled at.
    template_filter : Compose, optional
        Filter chain applied to each rotated template, evaluated at the template box.
    target_filter : Compose, optional
        Filter chain, evaluated at each bucket's transform size.
    target_mask : BoxReader, optional
        Mask over the full target, read chunk by chunk alongside it.
    background : Array, optional
        Phase-scrambled null shaped like ``template``.
    invert_target : bool, default False
        Negate each chunk as it is read.
    out : Allocator, optional
        Where the assembled result is written, in RAM by default. Pass
        ``memmap_sink`` to put it on disk. A reducer whose state
        has no target extent ignores it.

    Returns
    -------
    State
        Reducer state over all chunks on the host, passed through
        :attr:`~tme.core.reducer.base.Reducer.result` if the reducer defines one.
        Target-sized leaves are the arrays allocated by ``out``.

    Raises
    ------
    ValueError
        If ``rotations`` is empty, the target or template shape differs from the plan,
        the target mask shape differs from the target, or ``devices`` is empty or
        exceeds ``plan.max_workers``, or ``background`` is given for a plan made
        without one.
    TypeError
        If ``reducer`` is a built reducer rather than a factory.
    """
    if isinstance(reducer, Reducer):
        raise TypeError(
            "run takes a reducer factory, such as max_over_rotations, not a reducer "
            "built for one geometry."
        )
    poses = Poses(rotation=rotations)
    poses.validate(batched=True, allow_empty=False)
    n = len(poses)

    ring = (None,) if devices is None else resolve_devices(devices)

    shape = tuple(int(x) for x in target.shape)
    if target_mask is not None and tuple(target_mask.shape) != shape:
        raise ValueError("target_mask must match target shape.")

    if plan is None:
        plan = plan_target(
            shape,
            template.shape,
            None,
            ms=ms,
            max_workers=len(ring),
            background=background is not None,
            pad_target=True,
        )
        ring = ring[: plan.max_workers]
    elif plan.target_shape != shape:
        raise ValueError(
            f"Target holds {shape}, plan was made for {plan.target_shape}."
        )
    elif plan.template_shape != tuple(template.shape):
        raise ValueError(
            f"Template holds {tuple(template.shape)}, plan was made for "
            f"{plan.template_shape}."
        )

    if len(ring) > plan.max_workers:
        raise ValueError(
            f"Plan supports at most {plan.max_workers} concurrent worker(s), "
            f"{len(ring)} device(s) were requested. Use fewer devices or make a "
            "new plan for that concurrency."
        )
    if background is not None and not plan.background:
        raise ValueError(
            "The plan was made without background correction, pass background=True "
            "to plan_target."
        )

    groups = pose_slices(n, plan.schedule.n_inner)

    arrays = dict(template=template, mask=mask, background=background)
    shared = Replicated(**jax.tree.map(_float32, arrays))
    dispatches = _dispatches(
        plan,
        reducer,
        ms,
        interp_order,
        rotations,
        groups,
        target_filter,
        template_filter,
    )

    result = None
    alloc = ram_sink if out is None else out

    # Fast accumulator for rotation group merges.
    merging: dict[TargetChunk, tuple[State, int]] = {}

    def prepare(dispatch: _Dispatch):
        return _prepare(dispatch, target, target_mask, plan.context, invert_target)

    def launch(
        dispatch: _Dispatch,
        device: jax.Device | None,
        prepared: tuple[np.ndarray, np.ndarray | None],
    ):
        return _launch(dispatch, device, prepared, shared)

    for dispatch, state in stream(dispatches, ring, launch, prepare):
        reducer, chunk = dispatch.reducer, dispatch.target_chunk
        if result is None:
            result = reducer.allocate(state, plan.target_shape, alloc)

        if len(groups) > 1:
            held, left = merging.pop(chunk, (None, len(groups)))
            if held is None:
                held = reducer.allocate(state, chunk.shape, ram_sink)
            held = reducer.absorb(held, state, (0,) * len(chunk.start))
            if left > 1:
                merging[chunk] = (held, left - 1)
                continue
            state = held

        result = reducer.absorb(result, state, chunk.start)

    finish = dispatches[0].reducer.result
    for leaf in jax.tree.leaves(result):
        if hasattr(leaf, "flush"):
            leaf.flush()
    return result if finish is None else finish(result, rotations)
