"""
Local pose refinement against a fixed reference.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from collections.abc import Callable, Sequence
from dataclasses import replace

import jax
import jax.numpy as jnp
import optax
from jax import Array, lax

from .evaluate import evaluator
from .evaluate.trace import varies
from .rotation import retract, rotation_dof
from .scores import Score
from .types import Poses, Specimen

__all__ = ["refine_batch", "refine_pose", "tangent_scale"]


def tangent_scale(template_shape: Sequence[int]) -> Array:
    """
    Per-coordinate scale that puts rotation and translation steps in voxels.

    Rotation entries are divided by the template radius, so a unit step moves the
    furthest point of the box by one voxel for rotation and translation alike.

    Parameters
    ----------
    template_shape : sequence of int
        Shape of the template box.

    Returns
    -------
    Array
        Length ``n_dof``, rotation entries first.
    """
    ndim = len(template_shape)
    n_rot = rotation_dof(ndim)
    radius = max(max(s - 1 for s in template_shape) / 2.0, 1.0)
    return jnp.concatenate([jnp.full(n_rot, 1.0 / radius), jnp.ones(ndim)])


def _descent(
    loss: Callable[..., Array],
    n_dof: int,
    ndim: int,
    search_radius: int,
    steps: int,
    lr: float,
    tol: float,
) -> tuple[tuple, Callable, Callable, Callable]:
    """
    Adam on ``loss(delta, *args)`` as the pieces of a while loop.

    Parameters
    ----------
    loss : callable
        Scalar objective ``loss(delta, *args)`` of the tangent vector.
    n_dof : int
        Length of the tangent vector.
    ndim : int
        Spatial dimensions, so the last ``ndim`` entries are the translation.
    search_radius : int
        Bound the translation is clipped to.
    steps : int
        Iteration cap, and the horizon the step size decays over.
    lr : float
        Step size, in voxels of displacement of the template's furthest point.
    tol : float
        Exit once one iteration moves the tangent less than this, in the same unit
        as ``lr``. Zero runs every step.

    Returns
    -------
    tuple
        The initial carry, ``moving(carry)``, ``step(carry, *args)``, and
        ``best(carry, *args)`` returning the best scoring tangent vector visited,
        its loss, and the iterations taken.
    """
    tx = optax.adam(optax.cosine_decay_schedule(lr, max(int(steps), 1), alpha=0.01))
    delta0 = jnp.zeros(n_dof)
    inf = jnp.asarray(jnp.inf)
    init = (jnp.int32(0), delta0, tx.init(delta0), inf, inf, delta0)

    def moving(carry: tuple) -> Array:
        i, _, _, moved, _, _ = carry
        return (i < steps) & (moved >= tol)

    def step(carry: tuple, *args) -> tuple:
        i, delta, opt_state, _, best, best_delta = carry
        value, grads = jax.value_and_grad(loss)(delta, *args)

        better = value < best
        best, best_delta = (
            jnp.where(better, value, best),
            jnp.where(better, delta, best_delta),
        )
        updates, opt_state = tx.update(grads, opt_state)
        stepped = optax.apply_updates(delta, updates)

        # Keep the template inside the patch and make objective non-periodic.
        stepped = stepped.at[n_dof - ndim :].set(
            jnp.clip(stepped[n_dof - ndim :], -search_radius, search_radius)
        )
        moved = jnp.linalg.norm(stepped - delta)
        return i + 1, stepped, opt_state, moved, best, best_delta

    def best(carry: tuple, *args) -> tuple[Array, Array, Array]:
        i, delta, _, _, best, best_delta = carry
        final = loss(delta, *args)
        better = final < best
        return jnp.where(better, delta, best_delta), jnp.where(better, final, best), i

    return init, moving, step, best


def _refine_delta(
    loss: Callable[[Array], Array],
    n_dof: int,
    ndim: int,
    search_radius: int,
    steps: int,
    lr: float,
    tol: float,
) -> tuple[Array, Array, Array]:
    """
    Adam on ``loss`` until the pose stops moving or ``steps`` runs out.

    Parameters are those of :func:`_descent`.

    Returns
    -------
    tuple
        Best scoring tangent vector visited, its loss, and the iterations taken.
    """
    init, moving, step, best = _descent(
        loss, n_dof, ndim, search_radius, steps, lr, tol
    )
    return best(lax.while_loop(moving, step, init))


def _packed(
    moving: Callable,
    step: Callable,
    carry: tuple,
    lanes: tuple,
    shrink: int = 4,
    smallest: int = 8,
) -> tuple:
    """
    Batched while loop that drops finished lanes.

    Once ``1 / shrink`` of the lanes are still moving, they continue as a smaller
    batch.

    Parameters
    ----------
    moving : callable
        ``moving(carry)`` for one lane.
    step : callable
        ``step(carry, *lane)`` for one lane.
    carry : tuple
        Initial carry, batched over lanes.
    lanes : tuple
        Arguments of ``step``, batched over lanes.
    shrink : int, optional
        Factor between batch sizes. Each size compiles ``step`` once.
        Defaults to 4.
    smallest : int, optional
        Batches are not shrunk below this size. Defaults to 8.

    Returns
    -------
    tuple
        Final carry of every lane.
    """
    size = jax.tree.leaves(carry)[0].shape[0]
    index = jnp.arange(size)
    alive = jax.vmap(moving)
    out = carry

    while True:
        keep = size // shrink if size // shrink >= smallest else 0

        def cond(carry: tuple, keep: int = keep) -> Array:
            return jnp.sum(alive(carry)) > keep

        def body(carry: tuple, lanes: tuple = lanes) -> tuple:
            running = alive(carry)
            stepped = jax.vmap(step)(carry, *lanes)
            return jax.tree.map(
                lambda new, old: jnp.where(
                    running.reshape((-1,) + (1,) * (new.ndim - 1)), new, old
                ),
                stepped,
                carry,
            )

        carry = lax.while_loop(cond, body, carry)
        out = jax.tree.map(lambda full, part: full.at[index].set(part), out, carry)
        if not keep:
            return out

        # Stable, so the lanes still moving come first.
        first = jnp.argsort(~alive(carry), stable=True)[:keep]
        index, carry, lanes = jax.tree.map(lambda x: x[first], (index, carry, lanes))
        size = keep


def refine_pose(
    patch: Array,
    spec: Specimen,
    pose0: Poses,
    ms: Score,
    anchor_offset: tuple[int, ...],
    interp_order: int,
    search_radius: int,
    *,
    steps: int = 100,
    lr: float = 0.05,
    tol: float = 0.0,
    mask_patch: Array | None = None,
    target_filter: Array | None = None,
) -> tuple[Poses, Array, Array]:
    """
    Refine ``pose0`` by gradient ascent on the score.

    Steps are taken in the tangent space of ``pose0``, scaled by
    :func:`tangent_scale` and applied through :func:`~tme.core.rotation.retract`.

    Parameters
    ----------
    patch : Array
        The particle's neighbourhood, already cut.
    spec : Specimen
        Reference template, its mask and its filter.
    pose0 : Poses
        Starting pose in patch coordinates. The translation is the template's
        anchor position.
    ms : Score
        Score declaration.
    anchor_offset : tuple of int
        Offset of the translation of ``pose0`` from the corner of the template
        box; see :func:`~tme.core.evaluate.frame.anchor_offset`.
    interp_order : int
        Spline order the rotation samples at.
    search_radius : int
        How far, in voxels per axis, the translation may move from ``pose0``.
        Zero fixes the translation and refines only the rotation.
    steps : int
        Iteration cap, and the horizon the step size decays over.
    lr : float
        Step size, in voxels of displacement of the template's furthest point.
    tol : float
        Exit once one iteration moves the pose less than this, in the unit of
        ``lr``. Zero runs every step. Keep it well below ``lr``, since the step
        size decay alone triggers values near it.
    mask_patch : Array, optional
        Target mask over the same neighbourhood, read only by MCC.
    target_filter : Array, optional
        Fourier filter over the target, on the grid the evaluator's
        ``prepare_patch`` applies it at.

    Returns
    -------
    pose : Poses
        Best pose visited.
    score : Array
        Score of that pose.
    keep : Array
        Whether the translation was fixed or stayed strictly within the search radius.
    """
    pose0.validate(batched=False, require_translation=True)
    ndim = pose0.rotation.shape[0]
    n_dof = rotation_dof(ndim) + ndim

    ev = evaluator(ms)
    template = ev.prepare_template(spec, ms)

    # Prepare the patch once and reuse its transform at every step.
    target = ev.prepare_patch(
        patch,
        ms,
        anchor_offset,
        mask_patch=mask_patch,
        target_filter=target_filter,
        template=template,
    )
    scale = tangent_scale(spec.data.shape)

    def loss(delta: Array):
        pose = retract(pose0, scale * delta)
        return -ev.score_at(
            target, template, pose.rotation, pose.translation, ms, interp_order
        )

    delta, value, _ = _refine_delta(loss, n_dof, ndim, search_radius, steps, lr, tol)

    # A positive radius excludes its boundary.
    moved = jnp.max(jnp.abs(delta[n_dof - ndim :]))
    keep = (search_radius == 0) | (moved < search_radius)
    return retract(pose0, scale * delta), -value, keep


def refine_batch(
    patches: Array,
    spec: Specimen,
    poses: Poses,
    ms: Score,
    anchor_offset: tuple[int, ...],
    interp_order: int,
    search_radius: int,
    *,
    steps: int = 100,
    lr: float = 0.05,
    tol: float = 0.0,
    mask_patches: Array | None = None,
    target_filter: Array | None = None,
) -> tuple[Poses, Array, Array]:
    """
    :func:`~tme.core.refine.refine_pose` over a stack of particles.

    ``patches`` and ``poses`` are paired along the leading axis. Poses can be taken
    from a :class:`~tme.io.pose_table.PoseTable` in the same patch frame::

        poses = pose_table.poses
        out, scores, keep = refine_batch(patches, spec, poses, ms, offset, 3, radius)
        refined = pose_table.replace(poses=out)[keep]

    Parameters
    ----------
    patches : Array
        Stack of already-cut neighbourhoods, one per particle.
    spec : Specimen
        Template, its mask and its filter, shared by every particle. A ``filter``
        with one more axis than the template is one filter per particle.
    poses : Poses
        Starting poses, ``(n, ndim, ndim)`` rotations and ``(n, ndim)``
        translations. See :func:`~tme.core.refine.refine_pose` for other arguments.
    mask_patches : Array, optional
        Stack of target mask neighbourhoods, one per particle, read only by MCC.

    Returns
    -------
    poses : Poses
        Best poses visited.
    scores : Array
        Score of each pose. Empty if there are no input poses.
    keep : Array
        Whether each translation was fixed or stayed strictly within the search
        radius. Empty if there are no input poses.
    """
    poses.validate(batched=True, require_translation=True)
    n = len(poses)
    if patches.shape[0] != n:
        raise ValueError("Provide one patch per pose.")
    if n == 0:
        dtype = jnp.result_type(patches.dtype, spec.data.dtype, jnp.float32)
        return poses, jnp.empty(0, dtype=dtype), jnp.empty(0, dtype=bool)

    ndim = poses.rotation.shape[-1]
    n_dof = rotation_dof(ndim) + ndim
    ev = evaluator(ms)

    filters = None
    if spec.filter is not None and spec.filter.ndim > spec.data.ndim:
        filters, spec = spec.filter, replace(spec, filter=None)
    prepared = ev.prepare_template(spec, ms)

    def template(filt: Array | None):
        return prepared if filt is None else replace(prepared, filter=filt)

    def prepare(patch: Array, filt: Array | None, mask_patch: Array | None):
        return ev.prepare_patch(
            patch,
            ms,
            anchor_offset,
            mask_patch=mask_patch,
            target_filter=target_filter,
            template=template(filt),
        )

    # Prepare each patch once and reuse its transform at every step.
    particles = (patches, filters, mask_patches)
    leaves, tree = jax.tree.flatten(jax.vmap(prepare)(*particles))

    # Leaves shared by all particles stay unbatched.
    own = varies(prepare, jax.tree.map(lambda x: x[0], particles))
    shared = [None if mine else leaf[0] for leaf, mine in zip(leaves, own)]
    targets = [leaf for leaf, mine in zip(leaves, own) if mine]
    scale = tangent_scale(spec.data.shape)

    def loss(delta: Array, rows: list, pose0: Poses, filt: Array | None):
        rows = iter(rows)
        target = tree.unflatten([next(rows) if s is None else s for s in shared])
        pose = retract(pose0, scale * delta)
        return -ev.score_at(
            target, template(filt), pose.rotation, pose.translation, ms, interp_order
        )

    init, moving, step, best = _descent(
        loss, n_dof, ndim, search_radius, steps, lr, tol
    )
    lanes = (targets, poses, filters)
    carry = jax.tree.map(lambda x: jnp.broadcast_to(x, (n, *x.shape)), init)
    carry = _packed(moving, step, carry, lanes)
    delta, value, _ = jax.vmap(best)(carry, *lanes)

    # A positive radius excludes its boundary.
    moved = jnp.max(jnp.abs(delta[:, n_dof - ndim :]), axis=-1)
    keep = (search_radius == 0) | (moved < search_radius)
    return jax.vmap(retract)(poses, scale * delta), -value, keep
