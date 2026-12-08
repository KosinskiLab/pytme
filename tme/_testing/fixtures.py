"""
Synthetic templates, targets, poses and results for tests.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from collections import namedtuple
from functools import cache
from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np

from ..core.types import Poses

if TYPE_CHECKING:
    from ..runtime.plan import TargetPlan

__all__ = [
    "ArrayReader",
    "blob_template",
    "match_result",
    "planted_target",
    "random_poses",
    "random_rotations",
    "spatial_scores",
]


def blob_template(
    n: int,
    n_blobs: int = 40,
    sigma: float | None = None,
    seed: int = 42,
    ndim: int = 3,
    rotation: np.ndarray | None = None,
    shift: np.ndarray | None = None,
    *,
    sigma_fraction: float = 0.2,
) -> np.ndarray:
    """
    Sphere-masked sum of Gaussians resembling a density map.

    Parameters
    ----------
    n : int
        Edge length of the cubic output.
    n_blobs : int, default 40
        Number of Gaussians.
    sigma : float, optional
        Standard deviation of each Gaussian in voxels. Defaults to
        ``sigma_fraction`` times the support radius.
    seed : int, default 42
        Seed of the generator drawing the blob positions.
    ndim : int, default 3
        Rank of the output.
    rotation : np.ndarray, optional
        Turns the density exactly, so that a pose with this rotation matches the
        unturned density. Defaults to none.
    shift : np.ndarray, optional
        Moves the density by a subvoxel amount per axis. Defaults to none.
    sigma_fraction : float, default 0.2
        Standard deviation as a fraction of the support radius when ``sigma``
        is omitted.

    Returns
    -------
    np.ndarray
        Density of shape ``(n,) * ndim``.
    """
    rng = np.random.default_rng(seed)
    shape = (n,) * ndim
    grid = np.indices(shape, dtype=np.float32)
    center = np.full(ndim, n // 2, dtype=np.float64)
    if shift is not None:
        center = center + np.asarray(shift)
    support = 0.45 * (n - 1)

    if sigma is None:
        sigma = sigma_fraction * support

    radius = max(support - 2.0 * sigma, 0.15 * support)
    positions = _sample_ball(rng, n_blobs, radius, ndim)
    if rotation is not None:
        positions = positions @ np.asarray(rotation, dtype=np.float64)
    out = np.zeros(shape, dtype=np.float32)
    for position in positions:
        out += np.exp(-_radius2(grid, center + position) / (2.0 * sigma**2))

    inside = _radius2(grid, tuple(float(c) for c in center)) <= support**2
    return (out * inside).astype(np.float32)


def planted_target(
    shape: tuple[int, ...],
    box: int,
    seed: int = 42,
    noise: float = 0.1,
    rotation: np.ndarray | None = None,
    shift: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, tuple[int, ...]]:
    """
    Target holding one copy of a template at a known offset.

    Parameters
    ----------
    shape : tuple of int
        Shape of the target.
    box : int
        Edge length of the template.
    seed : int, default 42
        Seed of the generator drawing the template, the offset and the noise.
    noise : float, default 0.1
        Standard deviation of additive Gaussian noise, relative to the template
        standard deviation. Zero adds none.
    rotation : np.ndarray, optional
        Rotation of the planted copy, see :func:`blob_template`. The returned
        template is unturned. Defaults to none.
    shift : np.ndarray, optional
        Subvoxel shift of the planted copy, see :func:`blob_template`. Defaults
        to none.

    Returns
    -------
    tuple
        Target, template, and the offset the template was planted at.
    """
    rng = np.random.default_rng(seed)
    template = blob_template(box, seed=seed, ndim=len(shape))
    offset = tuple(int(rng.integers(0, s - box + 1)) for s in shape)
    planted = template
    if rotation is not None or shift is not None:
        planted = blob_template(
            box, seed=seed, ndim=len(shape), rotation=rotation, shift=shift
        )

    target = np.zeros(shape, dtype=np.float32)
    target[tuple(slice(o, o + box) for o in offset)] = planted
    if noise:
        target += rng.normal(scale=noise * template.std(), size=shape)
    return target.astype(np.float32), template, offset


def spatial_scores() -> list[str]:
    """Names of the registered scores evaluated in real space."""
    from ..core.evaluate import evaluator, spatial
    from ..core.registry import SCORES

    return [n for n in sorted(SCORES) if evaluator(SCORES[n]) is spatial]


def _radius2(grid: np.ndarray, center: tuple[float, ...]) -> np.ndarray:
    """Squared distance of every grid point from ``center``."""
    return sum((grid[i] - center[i]) ** 2 for i in range(grid.shape[0]))


def _sample_ball(
    rng: np.random.Generator, count: int, radius: float, ndim: int
) -> np.ndarray:
    """Draw ``count`` points uniformly from a ball of the given radius."""
    directions = rng.normal(size=(count, ndim))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    return directions * radius * rng.uniform(size=(count, 1)) ** (1.0 / ndim)


def random_rotations(n: int, ndim: int = 3, seed: int = 0) -> np.ndarray:
    """
    Uniformly random rotation matrices.

    Parameters
    ----------
    n : int
        Number of rotations.
    ndim : int, default 3
        Rank of the rotations.
    seed : int, default 0
        Seed of the generator.

    Returns
    -------
    np.ndarray
    """
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.normal(size=(n, ndim, ndim)))

    q = q * np.sign(np.diagonal(r, axis1=1, axis2=2))[:, None, :]
    q[np.linalg.det(q) < 0, :, 0] *= -1

    return q.astype(np.float32)


def random_poses(n: int, ndim: int = 3, seed: int = 0) -> Poses:
    """
    Uniformly random rotations with zero translation.

    Parameters
    ----------
    n : int
        Number of poses.
    ndim : int, default 3
        Rank of the rotations.
    seed : int, default 0
        Seed of the generator.

    Returns
    -------
    Poses
    """
    return Poses(
        rotation=jnp.asarray(random_rotations(n, ndim, seed)),
        translation=jnp.zeros((n, ndim), jnp.float32),
    )


class ArrayReader:
    """
    Array exposing ``shape``, ``dtype`` and slicing, recording every read.

    Parameters
    ----------
    data : np.ndarray
        Array to serve.

    Attributes
    ----------
    reads : list
        Regions served, in order.
    """

    def __init__(self, data: np.ndarray):
        self.data = np.asarray(data)
        self.reads = []

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    @property
    def dtype(self):
        return self.data.dtype

    def __getitem__(self, region: tuple[slice, ...]):
        self.reads.append(region)
        return self.data[region]


def match_result(
    scores: np.ndarray,
    rotation_index: np.ndarray,
    rotations: np.ndarray,
    mean_square: float = 0.25,
    target_origin: tuple[float, ...] = (0.0, 0.0, 0.0),
    spacing: float | tuple[float, ...] = 1.0,
    *,
    target_path: str = "target.mrc",
    template_path: str | None = None,
    template_mask_path: str | None = None,
    source_shape: tuple[int, ...] | None = None,
    crop_ratio: tuple[int, int] = (1, 1),
):
    """Score volume result in the layout ``tme.cli.match`` writes."""
    from ..cli._common import MatchMetadata

    spacing = np.full(np.ndim(scores), spacing, dtype=float)
    p, q = crop_ratio
    metadata = MatchMetadata(
        target_origin=np.asarray(target_origin, dtype=float),
        spacing=spacing,
        target_path=target_path,
        template_path=template_path,
        template_mask_path=template_mask_path,
        source_shape=np.shape(scores) if source_shape is None else source_shape,
        source_spacing=tuple(spacing / (p / q)),
        crop_ratio=crop_ratio,
    )
    result_type = namedtuple(
        "Result",
        ("scores", "rotation_index", "rotations", "mean_square", "metadata"),
    )
    return result_type(
        scores=np.asarray(scores),
        rotation_index=np.asarray(rotation_index),
        rotations=np.asarray(rotations),
        mean_square=np.float32(mean_square),
        metadata=metadata,
    )


def with_padding(plan: "TargetPlan", pad_target: bool) -> "TargetPlan":
    """The same chunks and schedule, run with or without padding."""
    from dataclasses import replace

    from ..core.geometry import Geometry

    buckets = {
        Geometry.build(
            geom.target_shape, geom.template_shape, pad_target=pad_target
        ): chunks
        for geom, chunks in plan.buckets.items()
    }
    return replace(plan, buckets=buckets)


@cache
def cross_correlation():
    """Raw cross-correlation of template and target, the engine's plainest check."""
    from ..core.scores import SpatialScore, _identity

    return SpatialScore(
        target_terms=(_identity,),
        template_terms=(lambda spec, n_obs: spec.data,),
        pairing=((0, 0),),
        response=lambda moments, n_obs: moments[0],
    )


def named_score(name: str):
    """The registered score ``name``, or :func:`cross_correlation` for ``"CC"``."""
    from ..core.registry import SCORES

    return cross_correlation() if name == "CC" else SCORES[name]
