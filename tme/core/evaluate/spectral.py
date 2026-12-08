"""
Evaluator for spectral scores, which rotate the template in Fourier space.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from functools import cache, partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, lax

from ..fourier import (
    inverse_scale,
    irfftn_at,
    multiplicity,
    pad_to,
    phase_ramp,
    rfftn_at,
)
from ..geometry import Geometry, anchor, rfft_shape
from ..scores import SpectralMoments, SpectralScore
from ..transform import (
    apply_filter,
    half_grid,
    in_range,
    prepare_spectrum,
    rotate_spectrum,
    spectrum_shape,
)
from ..types import MaskPolicy, Specimen
from .frame import box_corner, crop, template_mask, transform_target
from .trace import reads, unrolled

__all__ = [
    "MapTarget",
    "PoseTarget",
    "Template",
    "antipode",
    "chunk_bytes",
    "patch_shape",
    "pose_bytes",
    "prepare_map",
    "prepare_patch",
    "prepare_template",
    "score_at",
    "score_map",
]


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Template:
    """
    Template prepared once for all rotations.

    Attributes
    ----------
    spectrum : Array
        Padded, gridding corrected spectrum of the windowed template.
    mask : Array or None
        Particle window, None for the whole box.
    filter : Array or None
        Template filter on the rfft grid.
    shape : tuple of int
        Template box shape.
    pad : int
        Padding factor of ``spectrum``.
    center : tuple of float
        Rotation centre in voxels.
    """

    spectrum: Array
    mask: Array | None
    filter: Array | None
    shape: tuple[int, ...] = field(metadata=dict(static=True))
    pad: int = field(metadata=dict(static=True))
    center: tuple[float, ...] = field(metadata=dict(static=True))


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class MapTarget:
    """
    Target chunk prepared once for all rotations.

    Attributes
    ----------
    terms : tuple of Array
        Transforms of the filtered target and, if the score reads
        ``target_power``, of its square.
    energy : Array or None
        ``target_power`` at every lag, None if the score does not read it.
    scale : None
        Spectral scores declare no scale.
    """

    terms: tuple
    energy: Array | None = None
    scale: None = None


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class PoseTarget:
    """
    Particle box prepared once for all poses.

    Attributes
    ----------
    index : Array
        Int32 half-grid frequencies of shape ``(n, d)``, the ``m`` with an
        antipode first.
    antipode : Array
        Int32 rows of their antipodes, of shape ``(m,)``, see :func:`antipode`.
    cross : Array
        Target side of the cross moment, of shape ``(n,)`` or ``(F, n)`` for
        ``F`` tilts. Use ``vmap`` over any additional leading axes.
    power : Array
        Weights of the template power, with the same shape as ``cross``.
    energy : Array or None
        ``target_power``, None if the score does not read it.
    shape : tuple of int
        Box shape.
    anchor_offset : tuple of int
        Offset of a reported position from the box corner.
    """

    index: Array
    antipode: Array
    cross: Array
    power: Array
    energy: Array | None
    shape: tuple[int, ...] = field(metadata=dict(static=True))
    anchor_offset: tuple[int, ...] = field(metadata=dict(static=True))


def prepare_template(
    spec: Specimen,
    ms: SpectralScore,
    pad: int = 2,
    center: Sequence[float] | None = None,
) -> Template:
    """
    Prepare a template for :func:`score_map` or :func:`score_at`.

    Parameters
    ----------
    spec : Specimen
        Template, its mask as the particle window, and its filter.
    ms : SpectralScore
        Score.
    pad : int, optional
        Padding factor of the spectrum. Defaults to 2.
    center : sequence of float, optional
        Rotation centre in voxels.
        Defaults to ``N // 2`` per axis.

    Returns
    -------
    :class:`~tme.core.evaluate.spectral.Template`

    Raises
    ------
    ValueError
        If ``ms.mask_policy`` is ``ROTATED``.
    """
    if ms.mask_policy is MaskPolicy.ROTATED:
        raise ValueError("Spectral scores take a static window, not a rotating mask.")
    mask = template_mask(spec, ms)

    data = spec.data if mask is None else spec.data * mask
    shape = tuple(int(n) for n in data.shape)
    if center is None:
        center = np.asarray(anchor(shape))

    return Template(
        spectrum=prepare_spectrum(data, pad, center),
        mask=mask,
        filter=spec.filter,
        shape=shape,
        pad=pad,
        center=tuple(float(c) for c in center),
    )


@cache
def _uses_target_power(ms: SpectralScore) -> bool:
    """``target_power`` costs a second target transform."""
    # The response is elementwise, so scalar moments are enough.
    s = jax.ShapeDtypeStruct((), jnp.float32)
    return reads(
        lambda cross, template, target: ms.response(
            SpectralMoments(cross, template, target)
        ),
        (s, s, s),
        2,
    )


def _prepare_target(
    target: Array,
    ms: SpectralScore,
    geom: Geometry,
    *,
    target_mask: Array | None = None,
    target_filter: Array | None = None,
) -> MapTarget:
    """Transform the target and, if ``ms`` reads ``target_power``, its square."""
    terms = (lambda t, mask: t, lambda t, mask: t * t)
    _, spectra = transform_target(
        target,
        terms if _uses_target_power(ms) else terms[:1],
        geom,
        target_mask=target_mask,
        target_filter=target_filter,
    )
    return MapTarget(terms=spectra)


def _energy(
    target: MapTarget, template: Template, ms: SpectralScore, geom: Geometry
) -> Array | None:
    """``target_power`` at every lag, which no rotation changes."""
    if not _uses_target_power(ms):
        return None

    window = template.mask
    if window is None:
        window = jnp.ones(template.shape, template.spectrum.real.dtype)
    weight = jnp.conj(
        rfftn_at(pad_to(window * window, geom.fast_shape), geom.fast_shape)
    )
    energy = irfftn_at(weight * target.terms[1], geom.fast_shape)
    # The transform leaves small negative values where the windowed target is zero.
    return jnp.maximum(energy, 0)


def prepare_map(
    target: Array,
    ms: SpectralScore,
    geom: Geometry,
    *,
    target_mask: Array | None = None,
    target_filter: Array | None = None,
    template: Template,
) -> MapTarget:
    """
    Prepare a target chunk for :func:`score_map`.

    Parameters
    ----------
    target : Array
        Target of shape ``geom.target_shape``, padded by
        :func:`~tme.core.geometry.target_padding` when ``geom.pad_target``.
    ms : SpectralScore
        Score.
    geom : Geometry
        Chunk geometry.
    target_mask : Array, optional
        Ignored by spectral scores.
    target_filter : Array, optional
        Target filter on ``geom.rfft_shape``.
    template : :class:`~tme.core.evaluate.spectral.Template`
        Output of :func:`prepare_template`.

    Returns
    -------
    :class:`~tme.core.evaluate.spectral.MapTarget`
    """
    prepared = _prepare_target(
        target, ms, geom, target_mask=target_mask, target_filter=target_filter
    )
    return replace(prepared, energy=_energy(prepared, template, ms, geom))


def _render_template(template: Template, rotation: Array) -> Specimen:
    """Rotate and filter the template, back in real space."""
    shape = template.shape
    v = rotate_spectrum(
        template.spectrum, rotation, shape, template.pad, template.center
    )
    if template.filter is not None:
        v = v * template.filter
    data = irfftn_at(v * inverse_scale(shape), shape)
    return Specimen(data=data, mask=template.mask)


def _moments(target: MapTarget, rendered: Specimen, geom: Geometry) -> SpectralMoments:
    """Moments of the rendered template against the target at every lag."""
    fast = geom.fast_shape
    windowed = rendered.data if rendered.mask is None else rendered.data * rendered.mask

    spectrum = jnp.conj(rfftn_at(pad_to(windowed, fast), fast))
    # Dot to force YNN.
    flat = rendered.data.ravel()
    return SpectralMoments(
        cross=irfftn_at(spectrum * target.terms[0], fast),
        template_power=jnp.dot(flat, flat, precision=lax.Precision.HIGHEST),
        target_power=target.energy,
    )


def _rendered(
    template: Template, background: Template | None, rotation: Array
) -> tuple[Specimen, Specimen | None]:
    """Render the template, and the null if there is one."""
    spec = _render_template(template, rotation)
    if background is None:
        return spec, None

    return spec, _render_template(background, rotation)


def _scored(
    target: MapTarget,
    ms: SpectralScore,
    geom: Geometry,
    spec: Specimen,
    null: Specimen | None,
) -> Array | tuple[Array, Array]:
    """Scores of a rendered template, and of the null if one was rendered."""
    out = crop(ms.response(_moments(target, spec, geom)), geom)
    if null is None:
        return out

    return out, crop(ms.response(_moments(target, null, geom)), geom)


def score_map(
    target: MapTarget,
    template: Template,
    rotation: Array,
    ms: SpectralScore,
    geom: Geometry,
    interp_order: int,
    *,
    background: Template | None = None,
) -> Array | tuple[Array, Array]:
    """
    Score one or more rotations at every translation.

    Parameters
    ----------
    target : :class:`~tme.core.evaluate.spectral.MapTarget`
        Output of :func:`prepare_map`.
    template : :class:`~tme.core.evaluate.spectral.Template`
        Output of :func:`prepare_template`.
    rotation : Array
        Rotation matrix of shape ``(d, d)`` or ``(k, d, d)``.
    ms : SpectralScore
        Score.
    geom : Geometry
        Chunk geometry.
    interp_order : int
        Ignored by spectral scores.
    background : :class:`~tme.core.evaluate.spectral.Template`, optional
        Prepared null.

    Returns
    -------
    Array
        Scores of shape ``geom.target_shape`` or ``(k, *geom.target_shape)``, and the
        null's if ``background`` is given.
    """
    rendered = partial(_rendered, template, background)
    scored = partial(_scored, target, ms, geom)

    rotation = jnp.asarray(rotation)
    if rotation.ndim == 2:
        return scored(*rendered(rotation))

    return unrolled(scored, jax.vmap(rendered)(rotation))


def patch_shape(
    template_shape: tuple[int, ...], search_radius: int, margin: int = 8
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """
    Padding and patch shape for refinement.

    Parameters
    ----------
    template_shape : tuple of int
        Template box shape.
    search_radius : int
        Maximum translation in voxels.
    margin : int, optional
        Padding in voxels. Defaults to 8.

    Returns
    -------
    tuple
        Padding before the box per axis, and the patch shape.

    Raises
    ------
    ValueError
        If ``search_radius`` is negative or ``margin`` is below one.
    """
    if search_radius < 0:
        raise ValueError("search_radius must not be negative.")
    if margin < 1:
        raise ValueError("margin must be at least one voxel.")
    shape = tuple(int(n) + 2 * margin for n in template_shape)
    return (margin,) * len(template_shape), shape


def _on_list(grid: Array, index: Array) -> Array:
    """Values of a half-grid array at ``index``, over its leading axes."""
    ndim = index.shape[-1]
    sizes = grid.shape[-ndim:]
    return grid[(..., *(index[:, a] % sizes[a] for a in range(ndim)))]


def antipode(index: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """
    Row of each frequency's antipode ``-k`` in ``index``.

    A list holding one member of each conjugate pair has no antipodes, except
    for frequencies that are their own.

    Parameters
    ----------
    index : np.ndarray
        Integer frequencies of shape ``(n, d)``.
    shape : tuple of int
        Shape of the real box.

    Returns
    -------
    np.ndarray
        Int32 rows of shape ``(n,)``, -1 where ``-k`` is not in ``index``.
    """
    index = np.asarray(index)
    rows = np.arange(len(index), dtype=np.int32)
    flat = np.ravel_multi_index(tuple((index % shape).T), shape)
    target = np.ravel_multi_index(tuple((-index % shape).T), shape)
    row = np.full(math.prod(shape), -1, dtype=np.int32)
    row[flat] = rows
    return np.where(target == flat, rows, row[target])


def _frequency_list(
    shape: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Frequency list of a box with its weights and antipodes."""
    grid = half_grid(shape)
    with jax.ensure_compile_time_eval():
        kept = grid[np.asarray(in_range(grid, shape))]
        weights = np.asarray(multiplicity(kept, shape))

    # Only frequencies with an antipode are symmetrised, so they lead the list.
    paired = antipode(kept, shape) >= 0
    order = np.argsort(~paired, kind="stable")
    kept, weights = kept[order], weights[order]
    count = len(kept)

    # TODO: Good on H100, but not ultimately decided.
    length = -(-count // 128) * 128

    index = np.zeros((length, len(shape)), dtype=np.int32)
    weight = np.zeros(length, dtype=np.float32)
    index[:count] = kept
    weight[:count] = weights
    return index, weight, antipode(kept[: paired.sum()], shape)


def prepare_patch(
    patch: Array,
    ms: SpectralScore,
    anchor_offset: tuple[int, ...],
    *,
    mask_patch: Array | None = None,
    target_filter: Array | None = None,
    template: Template,
) -> PoseTarget:
    """
    Prepare a particle box for :func:`score_at`, filtered and then windowed.

    Parameters
    ----------
    patch : Array
        Particle patch, the template box plus the margin of :func:`patch_shape`.
    ms : SpectralScore
        Score.
    anchor_offset : tuple of int
        Offset of a reported position from the box corner, see
        :func:`~tme.core.evaluate.frame.anchor_offset`.
    mask_patch : Array, optional
        Ignored by spectral scores.
    target_filter : Array, optional
        Target filter on the rfft grid of the patch.
    template : :class:`~tme.core.evaluate.spectral.Template`
        Prepared template, supplying the window and the template filter. A
        leading axis on that filter gives one filter per particle.

    Returns
    -------
    :class:`~tme.core.evaluate.spectral.PoseTarget`

    Raises
    ------
    ValueError
        If ``patch`` or ``anchor_offset`` has the wrong number of dimensions,
        or ``patch`` is not the template box with an equal margin on each side.
    """
    shape = template.shape
    if patch.ndim != len(shape):
        raise ValueError(
            f"The patch must have {len(shape)} spatial dimensions; "
            f"got shape {tuple(patch.shape)}."
        )

    if len(anchor_offset) != len(shape):
        raise ValueError("anchor_offset must have one entry per spatial dimension.")

    margin = tuple((int(p) - n) // 2 for p, n in zip(patch.shape, shape))
    if any(m < 0 or p != n + 2 * m for m, p, n in zip(margin, patch.shape, shape)):
        raise ValueError(
            f"The patch {tuple(patch.shape)} must be the template box {shape} "
            "with an equal margin on each side."
        )
    size = math.prod(shape)
    index, weight, antipode = (jnp.asarray(a) for a in _frequency_list(shape))

    # Filtered before the window, as score_map sees the target.
    if target_filter is not None:
        patch = apply_filter(patch, target_filter)
    patch = patch[tuple(slice(m, m + n) for m, n in zip(margin, shape))]

    window = template.mask
    spectrum = rfftn_at(patch if window is None else patch * window, shape)

    cross = weight * _on_list(spectrum, index) / size
    power = weight / size

    # Filtering here lets particles with their own filters share one rotated template.
    if template.filter is not None:
        g = _on_list(template.filter, index)
        cross = jnp.conj(g) * cross
        power = jnp.abs(g) ** 2 * power

    energy = None
    # Every frequency of the box, so the energy matches its real-space definition.
    if _uses_target_power(ms):
        full = multiplicity(half_grid(shape), shape).reshape(
            spectrum.shape[-len(shape) :]
        )
        energy = jnp.sum(full * (spectrum.real**2 + spectrum.imag**2)) / size

    return PoseTarget(
        index=index,
        antipode=antipode,
        cross=cross,
        power=power,
        energy=energy,
        shape=shape,
        anchor_offset=tuple(o + m for o, m in zip(anchor_offset, margin)),
    )


def score_at(
    target: PoseTarget,
    template: Template,
    rotation: Array,
    translation: Array,
    ms: SpectralScore,
    interp_order: int,
    precision: lax.Precision | lax.DotAlgorithmPreset = lax.Precision.HIGHEST,
) -> Array:
    """
    Score one rotation at one or more translations.

    Parameters
    ----------
    target : :class:`~tme.core.evaluate.spectral.PoseTarget`
        Output of :func:`prepare_patch`. To score tilts, stack ``cross`` and
        ``power`` to shape ``(F, m)`` for ``F`` tilts sampled on the same
        frequency indices. Keep ``index`` and ``antipode`` shared.
    template : :class:`~tme.core.evaluate.spectral.Template`
        Output of :func:`prepare_template`.
    rotation : Array
        Rotation matrix of shape ``(d, d)``, or ``(F, d, d)`` for ``F`` tilts.
        Each tilt matrix maps slice frequencies into the template. For a
        tomogram-to-template rotation ``P``, use ``P @ geometry.rotations()``.
    translation : Array
        Translation of shape ``(d,)`` or ``(n, d)``, or ``(F, d)`` or
        ``(F, n, d)`` with tilts, each in the frame of its tilt.
    ms : SpectralScore
        Score.
    interp_order : int
        Ignored by spectral scores.
    precision : lax.Precision or lax.DotAlgorithmPreset, optional
        Precision of the cross contraction. Defaults to HIGHEST.

    Returns
    -------
    Array
        Scores of shape ``()`` or ``(n,)``. With tilts, the moments sum over
        all tilts and frequencies.

    Raises
    ------
    ValueError
        If ``ms`` reads ``target_power`` and the target has no energy. Tilted
        scoring requires compatible rotation, translation, cross and power
        shapes and a score that omits ``target_power``.
    """
    rotation = jnp.asarray(rotation)
    translation = jnp.asarray(translation)
    tilted = rotation.ndim == 3
    if tilted:
        _check_tilts(target, rotation, translation, ms)
    elif target.cross.ndim == 2:
        raise ValueError("The target has a tilt axis but the rotation has none.")
    elif _uses_target_power(ms) and target.energy is None:
        raise ValueError("The score reads target_power but the target has no energy.")

    v = _gathered(template, rotation, target)

    # Guarantee contraction in the precision of the target.
    v = v.astype(target.cross.dtype)

    paired = target.antipode.shape[0]
    head = v[..., :paired]
    mean = (head + jnp.conj(head[..., target.antipode])) / 2

    # Faster on CPU than an indexed update of the leading rows.
    pad = [(0, 0)] * (v.ndim - 1) + [(0, v.shape[-1] - paired)]
    v = v + jnp.pad(mean - head, pad)
    corner = box_corner(translation, target.anchor_offset)
    if tilted and corner.ndim == 3:
        # Translations first give b as (n, F, m), whose tilts fold without a copy.
        corner = corner.swapaxes(0, 1)

    b = target.cross * phase_ramp(target.shape, -corner, target.index)

    # Template first keeps a vmap's rotation axis major in the GEMM output.
    v_ri = jnp.concatenate([v.real, v.imag], axis=-1)
    b_ri = jnp.concatenate([b.real, b.imag], axis=-1)
    power = v.real**2 + v.imag**2
    weights = target.power
    if tilted:
        v_ri = v_ri.reshape(-1)
        power, weights = power.reshape(-1), weights.reshape(-1)
        b_ri = b_ri.reshape(*b_ri.shape[:-2], b_ri.shape[-2] * b_ri.shape[-1])

    return ms.response(
        SpectralMoments(
            cross=jnp.dot(v_ri, b_ri.T, precision=precision),
            template_power=jnp.dot(power, weights, precision=lax.Precision.HIGHEST),
            target_power=target.energy,
        )
    )


def _check_tilts(
    target: PoseTarget, rotation: Array, translation: Array, ms: SpectralScore
) -> None:
    """Validate the shared frequency list and one pose per tilt."""
    n_tilts, ndim = rotation.shape[0], len(target.shape)
    if rotation.shape[1:] != (ndim, ndim) or n_tilts == 0:
        raise ValueError(
            f"Expected tilt rotations of shape (F, {ndim}, {ndim}) with F >= 1."
        )
    if (
        translation.ndim not in (2, 3)
        or translation.shape[0] != n_tilts
        or translation.shape[-1] != ndim
    ):
        raise ValueError(
            f"Expected tilt translations of shape ({n_tilts}, {ndim}) "
            f"or ({n_tilts}, n, {ndim})."
        )
    expected = (n_tilts, target.index.shape[0])
    if target.cross.shape != expected or target.power.shape != expected:
        raise ValueError(f"Expected tilt cross and power of shape {expected}.")
    if _uses_target_power(ms):
        raise ValueError("Scores reading target_power do not take a tilt axis.")


def _gathered(template: Template, rotation: Array, target: PoseTarget) -> Array:
    """Template spectrum on the target frequencies, one row per tilt."""
    gather = partial(
        rotate_spectrum,
        template.spectrum,
        shape=template.shape,
        pad=template.pad,
        center=template.center,
        index=target.index,
    )
    if rotation.ndim == 3:
        return jax.vmap(gather)(rotation)

    return gather(rotation)


def _context_bytes(
    geom: Geometry,
    ms: SpectralScore,
    pad: int,
    background: bool,
) -> int:
    """Bytes a chunk holds outside the rotation loop."""
    nbytes = math.prod(geom.target_shape) * 4 + math.prod(geom.rfft_shape) * 8
    if _uses_target_power(ms):
        nbytes += math.prod(geom.fast_shape) * 4
    templates = 2 if background else 1
    nbytes += templates * math.prod(spectrum_shape(geom.template_shape, pad)) * 8
    return int(nbytes)


def _rotation_loop_bytes(geom: Geometry, rotation_batch: int, background: bool) -> int:
    """Bytes one rotation step holds."""
    rotation_batch = int(rotation_batch)
    if rotation_batch < 1:
        raise ValueError(f"rotation_batch must be at least one, got {rotation_batch}.")

    box = geom.template_shape
    fast = math.prod(geom.fast_shape)
    rfft_box = math.prod(rfft_shape(box))

    # Each rotation keeps a spectrum and a volume, the transforms one more volume once.
    per_rotation = (
        rfft_box * 8 + math.prod(box) * 4 + math.prod(geom.rfft_shape) * 8 + fast * 4
    )
    if not background:
        # XLA may keep a full response intermediate per rotation.
        return int(rotation_batch * (per_rotation + fast * 4) + fast * 4)

    # The null is scored like the template, and its running maximum is kept.
    held = fast * 4 + math.prod(geom.target_shape) * 4
    return int(2 * rotation_batch * per_rotation + held)


def chunk_bytes(
    geom: Geometry,
    ms: SpectralScore,
    *,
    rotation_batch: int = 1,
    background: bool = False,
    interp_order: int = 3,
) -> int:
    """
    Device bytes of one target chunk on one worker, without the reducer.

    Parameters
    ----------
    geom : Geometry
        Chunk geometry.
    ms : SpectralScore
        Score.
    rotation_batch : int, optional
        Rotations evaluated together. Defaults to 1.
    background : bool, optional
        Whether a null template is scored alongside. Defaults to False.
    interp_order : int, optional
        Ignored by spectral scores.

    Returns
    -------
    int

    Raises
    ------
    ValueError
        If ``rotation_batch`` is below one.
    """
    # prepare builds the match template at prepare_template's default pad.
    context = _context_bytes(geom, ms, pad=2, background=background)
    return context + _rotation_loop_bytes(geom, rotation_batch, background)


def pose_bytes(
    patch_shape: tuple[int, ...],
    template_shape: tuple[int, ...],
    interp_order: int,
    filter_shape: tuple[int, ...] | None = None,
) -> int:
    """
    Device bytes of one refinement pose.

    Parameters
    ----------
    patch_shape : tuple of int
        Particle box shape.
    template_shape : tuple of int
        Template box shape.
    interp_order : int
        Ignored by spectral scores.
    filter_shape : tuple of int, optional
        Shape of a per-particle template filter.

    Returns
    -------
    int
    """
    # The template spectrum is shared by all poses and not counted.
    ndim = len(template_shape)
    length = len(_frequency_list(tuple(template_shape))[0])
    rfft = math.prod(rfft_shape(patch_shape))
    nbytes = 4 * math.prod(patch_shape) + 8 * rfft + 8 * 4 * length

    # The reverse-pass factor comes from Likelihood.
    nbytes += 8 * 2**ndim * ndim * length
    if filter_shape is not None:
        nbytes += 4 * math.prod(filter_shape) + 8 * length
    return int(nbytes)
