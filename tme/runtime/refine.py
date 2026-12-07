"""
Stream a set of particles through the refinement kernel.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace

import jax
import numpy as np
from jax import Array

from ..core.evaluate import evaluator
from ..core.evaluate.frame import anchor_offset
from ..core.geometry import Geometry
from ..core.refine import refine_batch
from ..core.scores import Score
from ..core.types import Poses, Specimen
from ..filters.apply import evaluate_filter, stacked_filter
from ..filters.compose import Compose
from .plan import PoseChunk, PosePlan, plan_poses
from .reader import BoxReader, box_origin, read_boxes
from .shard import Replicated, place, resolve_devices, stream

__all__ = [
    "RefineResult",
    "patch_origins",
    "run",
]


def patch_origins(
    translations: np.ndarray,
    geom: Geometry,
    target_shape: tuple[int, ...],
    search_radius: int,
    ms: Score,
) -> tuple[np.ndarray, np.ndarray, tuple[int, ...]]:
    """
    Where each particle's patch is cut from, and whether the target holds its box.

    Parameters
    ----------
    translations : np.ndarray
        Anchor voxel of each particle in target coordinates, ``(n, ndim)``.
    geom : Geometry
        Geometry whose template box and anchor the patch is built around.
    target_shape : tuple of int
        Shape of the target.
    search_radius : int
        Maximum translation in voxels.
    ms : Score
        Score declaration, whose evaluator sets the padding and the patch shape.

    Returns
    -------
    tuple
        Integer origins, ``(n, ndim)``; whether the box stays inside the target
        everywhere the search radius lets it move, ``(n,)``; and the patch shape
        every origin was derived against.
    """
    margins, shape = evaluator(ms).patch_shape(geom.template_shape, search_radius)
    corner = box_origin(translations, anchor_offset(geom))

    box = np.asarray(geom.template_shape, dtype=np.int64)
    extent = np.asarray(target_shape, dtype=np.int64)
    inside = np.all(
        (corner - search_radius >= 0) & (corner + box + search_radius <= extent),
        axis=-1,
    )
    return corner - np.asarray(margins, dtype=np.int64), inside, shape


@dataclass(frozen=True, slots=True)
class RefineResult:
    """
    Batched refinement results stored on the host.

    Attributes
    ----------
    poses : Poses
        Refined poses, with the input pose where ``success`` is false.
    score : np.ndarray
        Refined score, NaN where ``success`` is false.
    success : np.ndarray
        False where a particle could not be refined.
    padded : np.ndarray
        True where the box reaches past the target within the search radius.
    """

    poses: Poses
    score: np.ndarray
    success: np.ndarray
    padded: np.ndarray


_refine_chunk = jax.jit(
    refine_batch,
    static_argnames=(
        "ms",
        "anchor_offset",
        "interp_order",
        "search_radius",
        "steps",
        "lr",
        "tol",
    ),
)


def run(
    target: BoxReader,
    template: Array,
    mask: Array | None,
    poses: Poses,
    plan: PosePlan | None = None,
    *,
    devices: bool | int | str | Sequence[jax.Device] | None = None,
    ms: Score,
    search_radius: int,
    interp_order: int = 1,
    steps: int = 100,
    lr: float = 0.05,
    tol: float = 0.0,
    template_filter: Compose | None = None,
    target_filter: Compose | None = None,
    target_mask: BoxReader | None = None,
    invert_target: bool = False,
    particle_args: dict | None = None,
) -> RefineResult:
    """
    Refine ``poses`` a chunk at a time, spread over ``devices``.

    Parameters
    ----------
    target : BoxReader
        Target, read only through the neighbourhoods each particle needs.
    template : Array
        Template density.
    mask : Array, optional
        Template mask, shaped like ``template``.
    poses : Poses
        Starting poses for the whole run, stacked along the leading axis. A
        translation corresponds to the anchor voxel in target coordinates.
    plan : PosePlan, optional
        Chunks of ``poses``, one per dispatch, from
        :func:`~tme.runtime.plan.plan_poses`. Defaults to one chunk per device
        in ``devices``.
    devices : bool or int or str or sequence, optional
        Devices to spread the work over, see :func:`~tme.runtime.shard.resolve_devices`.
        ``True`` uses every device and ``None`` one local worker. At most
        ``plan.max_workers``, fewer queue the same chunks.
    ms : Score
        Score declaration.
    search_radius : int
        Movement budget in voxels per axis. Zero refines only the rotation.
    interp_order : int, default 1
        Spline order each rotated template is sampled at.
    steps : int, default 100
        Gradient steps per particle.
    lr : float, default 0.05
        Step size, in voxels of displacement of the template's furthest point, see
        :func:`~tme.core.refine.tangent_scale`.
    tol : float, default 0.0
        Convergence threshold in the unit of ``lr``. Zero runs every step.
    template_filter : Compose, optional
        Filter applied to each rotated template, evaluated once for the run unless
        ``particle_args`` asks for a chain per particle.
    target_filter : Compose, optional
        Filter applied to each target patch, evaluated once for the run at the patch
        shape :func:`patch_origins` reports.
    target_mask : BoxReader, optional
        Mask over the target, read by the scores that take one.
    invert_target : bool, default False
        Negate every patch after it is cut, before it is filtered.
    particle_args : dict, optional
        Per-particle arguments of ``template_filter``, a pytree whose leaves have a
        leading axis aligned with ``poses``, see
        :func:`~tme.filters.apply.stacked_filter`.

    Returns
    -------
    RefineResult
        One row per pose, in input order. Rows that did not refine keep their input
        pose and a NaN score, with ``success`` False.

    Raises
    ------
    ValueError
        If either pose field is missing, the row counts differ, ``plan`` was made for
        a different number of poses, the target mask shape differs from the target,
        or ``devices`` exceeds ``plan.max_workers``.
    """
    poses.validate(batched=True, require_translation=True)
    n = len(poses)
    start_translation = np.asarray(poses.translation, dtype=np.float64)
    start_rotation = np.asarray(poses.rotation, dtype=np.float32)

    target_shape = tuple(int(s) for s in target.shape)
    if target_mask is not None and tuple(target_mask.shape) != target_shape:
        raise ValueError("target_mask must match target shape.")

    geom = Geometry.build(target_shape, tuple(int(s) for s in template.shape))
    offset = anchor_offset(geom)
    origins, inside, patch_shape = patch_origins(
        start_translation, geom, target_shape, search_radius, ms
    )

    # A patch outside the target is discarded, so any patch inside stands in.
    overlaps = np.all(
        (origins < target_shape) & (origins + np.asarray(patch_shape) > 0), axis=1
    )
    reads = np.where(overlaps[:, None], origins, 0)
    translation = start_translation.copy()
    rotation = start_rotation.copy()
    score = np.full(n, np.nan, np.float32)
    success = np.zeros(n, dtype=bool)
    result = RefineResult(
        poses=Poses(rotation=rotation, translation=translation),
        score=score,
        success=success,
        padded=~inside,
    )
    ring = (None,) if devices is None else resolve_devices(devices)
    if plan is None:
        plan = plan_poses(
            n,
            template.shape,
            None,
            ms=ms,
            search_radius=search_radius,
            max_workers=len(ring),
        )
        ring = ring[: plan.max_workers]
    elif plan.n_poses != n:
        raise ValueError(
            f"The plan was cut for {plan.n_poses} poses, the table holds {n}."
        )
    if not len(plan.chunks):
        return result

    if len(ring) > plan.max_workers:
        raise ValueError(
            f"Plan supports at most {plan.max_workers} concurrent worker(s), "
            f"{len(ring)} device(s) were requested. Use fewer devices or make a "
            "new plan for that concurrency."
        )

    stack = None
    if particle_args is not None:
        stack = stacked_filter(template_filter, tuple(geom.template_shape))
        template_filter = None

    template_filter = evaluate_filter(template_filter, tuple(geom.template_shape))
    target_filter = evaluate_filter(target_filter, patch_shape)
    held = Replicated(
        spec=Specimen(
            data=np.asarray(template, np.float32),
            mask=None if mask is None else np.asarray(mask, np.float32),
            filter=template_filter,
        ),
        target_filter=target_filter,
    )

    def rows(chunk: PoseChunk) -> np.ndarray:
        """Rows of ``chunk``, the last repeated so all chunks have one shape."""
        index = np.arange(chunk.start, chunk.start + plan.largest)
        return np.minimum(index, chunk.stop - 1)

    def prepare(chunk: PoseChunk) -> tuple[np.ndarray, np.ndarray | None]:
        """Cut the patches of ``chunk``, on the stream's prepare thread."""
        chunk_origins = reads[rows(chunk)]
        # Use the same symmetric padding as matching.
        cut, _ = read_boxes(target, chunk_origins, patch_shape, edge="symmetric")
        if invert_target:
            cut = -cut

        masks = None
        if target_mask is not None:
            masks, _ = read_boxes(
                target_mask, chunk_origins, patch_shape, edge="symmetric"
            )
        return cut, masks

    def launch(
        chunk: PoseChunk,
        device: jax.Device | None,
        prepared: tuple[np.ndarray, np.ndarray | None],
    ):
        arrays = held(device)
        spec, filt = arrays["spec"], arrays["target_filter"]
        cut, masks = prepared
        index = rows(chunk)

        if stack is not None:
            args = jax.tree.map(lambda x: x[index], particle_args)
            with jax.default_device(device):
                spec = replace(spec, filter=place(stack(args), device))

        local = Poses(
            rotation=start_rotation[index],
            translation=(start_translation[index] - origins[index]).astype(np.float32),
        )
        return _refine_chunk(
            place(cut, device),
            spec,
            place(local, device),
            ms,
            offset,
            int(interp_order),
            int(search_radius),
            steps=int(steps),
            lr=float(lr),
            tol=float(tol),
            mask_patches=None if masks is None else place(masks, device),
            target_filter=filt,
        )

    for chunk, (out, chunk_score, keep) in stream(plan.chunks, ring, launch, prepare):
        lo, hi = chunk.start, chunk.stop
        # Rows past the chunk repeat its last particle.
        out, chunk_score, keep = jax.tree.map(
            lambda x: x[: chunk.size], (out, chunk_score, keep)
        )
        poses_finite = np.isfinite(out.rotation).all(axis=(1, 2)) & (
            np.isfinite(out.translation).all(axis=1)
        )
        kept = keep & overlaps[lo:hi] & np.isfinite(chunk_score) & poses_finite

        if search_radius != 0:
            translation[lo:hi] = np.where(
                kept[:, None],
                out.translation.astype(np.float64) + origins[lo:hi],
                start_translation[lo:hi],
            )
        rotation[lo:hi] = np.where(
            kept[:, None, None], out.rotation, start_rotation[lo:hi]
        )
        score[lo:hi] = np.where(kept, chunk_score, np.nan)
        success[lo:hi] = kept

    return result
