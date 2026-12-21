"""
``pytme pick`` particles from score volumes.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import argparse
import logging
import re
import sys
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import replace
from fractions import Fraction
from os.path import basename, exists, isdir
from typing import TYPE_CHECKING

import numpy as np

from ..core.geometry import anchor
from ..runtime.reader import box_origin, read_boxes
from ..utils.tile import box_shape, grow, tile
from . import _common

if TYPE_CHECKING:
    from ..core.reducer.peaks import PeakState

logger = logging.getLogger("tme.pick")

__all__ = ["get_parser", "main"]

# Convention used in pytme match.
NO_ROTATION = -1

# Names from pre 1.0 convention.
PEAK_CALLERS = {
    "PeakCallerMaximumFilter": "max_filter",
    "PeakCallerRecursiveMasking": "recursive_masking",
}
FORMATS = ("relion4", "relion5")

_DROPPED_CALLERS = ("PeakCallerSort", "PeakCallerFast", "PeakCallerScipy")
_MOVED_FORMATS = ("alignment", "orientations", "extraction")


def get_parser() -> argparse.ArgumentParser:
    """Build the command parser without parsing arguments or preparing a run."""
    parser = argparse.ArgumentParser(
        description="Extract picks from template matching results.",
        formatter_class=_common.HelpFormatter,
    )
    io_group = parser.add_argument_group("Input / Output")
    peak_group = parser.add_argument_group("Peak Calling")
    additional_group = parser.add_argument_group("Additional Parameters")

    io_group.add_argument(
        "--input",
        "-i",
        "--input-file",
        "--input-files",
        dest="input_file",
        required=True,
        nargs="+",
        type=_common.existing_file,
        metavar="FILE",
        action=_common.AliasedAction,
        deprecated=["--input-file", "--input-files"],
        help="pytme match results on the same grid (up to 128). The last input "
        "supplies the template and mask.",
    )
    io_group.add_argument(
        "--background-file",
        "-b",
        "--background-files",
        dest="background_file",
        nargs="+",
        type=_common.existing_file,
        metavar="FILE",
        default=[],
        action=_common.AliasedAction,
        deprecated=["--background-files"],
        help="Background match results on the input grid, e.g. from a "
        "phase-scrambled template (pytme template --scramble-phases).",
    )
    io_group.add_argument(
        "--search-mask",
        "-M",
        "--target-mask",
        dest="search_mask",
        type=_common.existing_file,
        action=_common.RenamedAction,
        help="Binary mask defining where peaks may be picked.",
    )
    io_group.add_argument(
        "--output",
        "-o",
        "--output-prefix",
        dest="output",
        action=_common.RenamedAction,
        deprecated=["--output-prefix"],
        help="Output STAR file (default: first input's basename + .star).",
    )

    io_group.add_argument(
        "-I",
        "--template-mask",
        type=_common.existing_file,
        help="Override the template mask used for PeakCallerRecursiveMasking "
        "and radius estimation.",
    )
    io_group.add_argument("--orientations", help=argparse.SUPPRESS)
    io_group.add_argument(
        "--template", type=_common.existing_file, help=argparse.SUPPRESS
    )

    io_group.add_argument(
        "--output-format",
        choices=[*FORMATS, *_MOVED_FORMATS],
        metavar="FORMAT",
        default="relion4",
        help="STAR coordinates in voxels (relion4) or centered Å (relion5).",
    )

    peak_group.add_argument(
        "--peak-caller",
        choices=[*PEAK_CALLERS, *_DROPPED_CALLERS],
        metavar="NAME",
        default="PeakCallerMaximumFilter",
        help="PeakCallerMaximumFilter finds local maxima. "
        "PeakCallerRecursiveMasking masks the rotated template shape around each "
        "pick.",
    )
    io_group.add_argument(
        "--warp-compatible-names",
        action="store_true",
        help="Use Warp-compatible .tomostar micrograph names.",
    )

    peak_group.add_argument(
        "--min-score",
        type=float,
        help="Minimum peak score. If --n-fp is also set, use the higher cutoff.",
    )
    peak_group.add_argument(
        "--max-score",
        type=float,
        help="Maximum peak score.",
    )
    peak_group.add_argument(
        "--exclusion-radius",
        type=_common.check_bounded_dtype(float, 0),
        default=None,
        help="Minimum distance between peaks in Å. Defaults to the distance from the "
        "template center to the nearest edge of its mask.",
    )
    peak_group.add_argument(
        "--edge-distance",
        type=_common.check_bounded_dtype(float, 0),
        default=None,
        help="Minimum distance of peaks from the target edge in Å.",
    )
    peak_group.add_argument(
        "--min-distance",
        type=_common.check_bounded_dtype(float, 0),
        default=None,
        help=argparse.SUPPRESS,
    )
    peak_group.add_argument(
        "--min-boundary-distance",
        type=_common.check_bounded_dtype(float, 0),
        default=None,
        help=argparse.SUPPRESS,
    )
    peak_group.add_argument(
        "--mask-edges",
        action="store_true",
        help="Exclude peaks within the template radius of the target edges. Ignored "
        "when --edge-distance is set.",
    )
    peak_group.add_argument(
        "--n-peaks",
        "--num-peaks",
        dest="n_peaks",
        type=_common.check_bounded_dtype(int, 1),
        action=_common.RenamedAction,
        help="Maximum number of peaks to report.",
    )
    peak_group.add_argument(
        "--peak-oversampling",
        type=_common.check_bounded_dtype(float, 1),
        help="Locate peaks on a finer grid (2 = half-voxel spacing).",
    )

    additional_group.add_argument(
        "--n-fp",
        "--n-false-positives",
        dest="n_false_positives",
        type=_common.check_positive,
        help="Set the minimum score for this expected number of false positives "
        "under Gaussian noise (Rickgauer et al. 2017).",
    )
    additional_group.add_argument("--snr", action="store_true", help=argparse.SUPPRESS)

    return parser


def parse_args(
    argv: list[str] | None = None, *, parser: argparse.ArgumentParser | None = None
):
    parser = get_parser() if parser is None else parser
    args = parser.parse_args(argv)

    if len(args.input_file) > 128:
        parser.error("--input accepts at most 128 matching results.")

    if args.peak_caller in _DROPPED_CALLERS:
        parser.error(f"--peak-caller {args.peak_caller} was DROPPED in version 1.0.")
    if args.output_format == "extraction":
        parser.error("--output-format extraction was DROPPED in version 1.0.")
    if args.output_format == "alignment":
        parser.error(
            "--output-format alignment MOVED in version 1.0 to 'pytme utils align'."
        )
    if args.output_format == "orientations":
        parser.error("--output-format orientations was DROPPED in version 1.0.")
    if args.snr:
        parser.error("--snr was DROPPED in version 1.0.")
    if args.orientations is not None:
        parser.error("--orientations was DROPPED in version 1.0.")

    _common.voxel_alias(parser, args, "--min-distance", "--exclusion-radius")
    _common.voxel_alias(parser, args, "--min-boundary-distance", "--edge-distance")

    criteria = (args.min_score, args.n_peaks, args.n_false_positives)
    if all(x is None for x in criteria):
        parser.error("Pass --min-score, --n-peaks or --n-false-positives.")

    # Every reducer needs a peak count.
    if args.n_peaks is None:
        args.n_peaks = 100_000

    if args.output is None:
        args.output = _common.file_stem(args.input_file[0])
    if not basename(args.output):
        parser.error(f"--output {args.output} names a directory, not a file.")
    if not args.output.lower().endswith(".star"):
        args.output = f"{args.output}.star"
    if isdir(args.output):
        parser.error(f"--output {args.output} is a directory.")
    _common.ensure_directory(args.output)

    return args


def minimum_score_from_fp(std: float, n_correlations: int, n_fp: float) -> float:
    """
    Score above which ``n_fp`` false positives are expected.

    Following Rickgauer et al. 2017, noise scores are normal with standard
    deviation ``std`` and the cutoff leaves ``n_fp`` of ``n_correlations`` draws
    above it.

    Parameters
    ----------
    std : float
        Standard deviation of the scores.
    n_correlations : int
        Number of correlations computed, translations times poses.
    n_fp : float
        Accepted number of false positives.

    Returns
    -------
    float

    Raises
    ------
    ValueError
        If ``n_correlations`` is not positive or the cutoff is not finite.
    """
    from scipy.special import erfcinv

    if n_correlations <= 0:
        raise ValueError("Cannot derive a threshold from zero correlations.")

    cutoff = float(erfcinv(2 * n_fp / n_correlations) * np.sqrt(2) * std)
    if not np.isfinite(cutoff):
        raise ValueError(
            f"No finite cutoff for {n_fp:g} false positives over {n_correlations} "
            f"correlations at score standard deviation {std:g}. Lower --n-fp "
            "or use --min-score."
        )
    return cutoff


def _block_shape(shape: tuple[int, ...], margin: int, budget: int) -> tuple[int, ...]:
    """Blocks whose regions fit ``budget``, halving the longest axis until they do."""
    block = list(shape)
    # Peak callers hold up to 9.4 volumes of the block, the host adds the merge.
    while (
        max(block) > 1
        and 48 * np.prod([min(b + 2 * margin, n) for b, n in zip(block, shape)])
        > budget
    ):
        axis = int(np.argmax(block))
        block[axis] = -(-block[axis] // 2)
    return tuple(block)


def _inner(region: tuple[slice, ...], shape: tuple[int, ...], edge: int) -> tuple:
    """The part of ``region`` at least ``edge`` from the faces of ``shape``."""
    return tuple(
        slice(max(edge - r.start, 0), max(n - edge - r.start, 0))
        for r, n in zip(region, shape)
    )


class _Merged:
    """Match results merged voxel by voxel, read one region at a time."""

    def __init__(
        self, results: list, backgrounds: Sequence = (), mask: Callable | None = None
    ):
        self.results, self.backgrounds, self.mask = results, backgrounds, mask
        self.shape = tuple(results[0].scores.shape)
        self.ndim, self.dtype = len(self.shape), np.dtype(np.float32)
        self.mean_square = max(
            float(np.asarray(r.mean_square).reshape(())) for r in results
        )
        # Set by statistics.
        self.mean, self.wins, self.best = 0.0, None, None

        table, self.lookups = {}, []
        for result in results:
            rotations = np.asarray(result.rotations)
            # +1 resolves a trailing NO_ROTATION slot.
            lookup = np.full(len(rotations) + 1, NO_ROTATION, np.int32)
            for i, rotation in enumerate(rotations):
                key = tuple(rotation.ravel())
                lookup[i] = table.setdefault(key, (len(table), rotation))[0]
            identity = np.array_equal(lookup[:-1], np.arange(len(rotations)))
            self.lookups.append(None if identity else lookup)
        self.rotations = np.stack([rotation for _, rotation in table.values()])

    @classmethod
    def open(
        cls,
        stack: ExitStack,
        foregrounds: Sequence[str],
        backgrounds: Sequence[str] = (),
    ) -> "_Merged":
        """Open the results at ``foregrounds`` and ``backgrounds`` in ``stack``."""
        from ..io.serialize import deserialize

        def load(path: str):
            data = stack.enter_context(deserialize(path)).value
            if not _common.is_score_volume(data):
                raise ValueError(f"{path} holds no score volume to pick from.")
            return data

        results = [load(path) for path in foregrounds]
        others = [load(path) for path in backgrounds]
        shape = tuple(results[0].scores.shape)
        metadata = results[0].metadata
        for path, data in zip((*foregrounds, *backgrounds), results + others):
            if data.scores.shape != shape:
                raise ValueError(
                    f"{path} has shape {data.scores.shape}, expected {shape}."
                )
            for field, label in (("spacing", "spacing"), ("target_origin", "origin")):
                found = np.asarray(getattr(data.metadata, field))
                expected = np.asarray(getattr(metadata, field))
                if not np.allclose(found, expected, rtol=0, atol=1e-6):
                    raise ValueError(
                        f"{path} has score grid {label} {found}, expected {expected}."
                    )
        return cls(results, others)

    def merge(self, region: tuple[slice, ...], rotations: bool = True) -> tuple:
        """
        Highest foreground score, its rotation and its input in ``region``.

        The rotation is ``None`` without ``rotations``, which saves reading it.
        """
        for i, (result, lookup) in enumerate(zip(self.results, self.lookups)):
            # NaN becomes -inf in the copy and loses every comparison.
            block = np.fmax(result.scores[region], -np.inf, dtype=np.float32)
            rotation = None
            if rotations:
                rotation = np.array(result.rotation_index[region], np.int32)
                rotation = rotation if lookup is None else lookup[rotation]
            if i == 0:
                scores, index, entity = block, rotation, np.zeros(block.shape, np.int8)
                continue

            wins = np.greater(block, scores)
            np.copyto(scores, block, where=wins)
            np.copyto(entity, i, where=wins)
            if rotations:
                np.copyto(index, rotation, where=wins)
        return scores, index, entity

    def background(self, region: tuple[slice, ...]) -> np.ndarray:
        """Highest background score in ``region``."""
        out = np.full(box_shape(region), -np.inf, np.float32)
        for result in self.backgrounds:
            np.fmax(out, result.scores[region], out=out)
        return out

    def read(self, region: tuple[slice, ...], rotations: bool = True) -> tuple:
        """Scores, rotation index and input in ``region``, masked and corrected."""
        scores, index, entity = self.merge(region, rotations)
        if self.mask is not None:
            scores[~self.mask(region)] = -np.inf

        if self.backgrounds:
            background = self.background(region)
            # A voxel no background reached keeps its score.
            reached = np.isfinite(background)
            scores[reached] -= background[reached]
            scores[reached] += self.mean
        return scores, index, entity

    def __getitem__(self, region: tuple[slice, ...]) -> np.ndarray:
        return self.read(region, rotations=False)[0]

    def statistics(self, block: tuple[int, ...], edge: int) -> int:
        """Scored voxels at least ``edge`` from a face. Sets the background mean."""
        n = len(self.results)
        scored, total, reached = 0, 0.0, 0
        claimed, best = np.zeros(n, np.int64), np.full(n, -np.inf)
        for core in tile(self.shape, block):
            scores, _, entity = self.merge(core, rotations=False)
            finite = np.isfinite(scores)
            for i in range(n if n > 1 else 0):
                won = finite & (entity == i)
                claimed[i] += won.sum()
                best[i] = max(best[i], np.max(scores, where=won, initial=-np.inf))

            if self.mask is not None:
                finite &= self.mask(core)

            scored += int(finite[_inner(core, self.shape, edge)].sum())

            if self.backgrounds:
                background = self.background(core)
                seen = np.isfinite(background)
                total += float(background[seen].sum(dtype=np.float64))
                reached += int(seen.sum())

        self.wins, self.best = claimed / np.prod(self.shape), best
        self.mean = np.float32(total / reached if reached else 0.0)
        return scored


def _identity_geometry(shape: tuple[int, ...]):
    """A geometry whose score frame is the target frame."""
    from ..core.geometry import Geometry

    shape = tuple(int(x) for x in shape)
    ndim = len(shape)
    return Geometry(
        target_shape=shape,
        template_shape=(1,) * ndim,
        fast_shape=shape,
        pad_target=False,
    )


def _rotation_table(rotations: np.ndarray, ndim: int) -> np.ndarray:
    """Rotation matrices with an identity appended, indexed by ``NO_ROTATION`` (-1)."""
    table = np.asarray(rotations, float).reshape(-1, ndim, ndim)
    return np.concatenate([table, np.eye(ndim)[None]])


def _oversample_peaks(
    scores: np.ndarray,
    positions: np.ndarray,
    factor: float,
    patch: int = 32,
    batch: int = 128,
) -> tuple:
    """
    Sub-voxel peak positions and scores from the upsampled DFT of [1]_.

    Parameters
    ----------
    scores : np.ndarray
        Score volume.
    positions : np.ndarray
        Integer peak positions, ``(n, d)``.
    factor : float
        Oversampling factor, the refinement resolves ``1 / factor`` voxels.
    patch : int, optional
        Side of the region around each peak the interpolant is built from.
    batch : int, optional
        Peaks upsampled per pass, defaults to 128.

    Returns
    -------
    tuple
        Refined positions, ``(n, d)``, and the interpolated scores there, ``(n,)``.

    References
    ----------
    .. [1] Manuel Guizar-Sicairos, Samuel T. Thurman, and James R. Fienup,
           "Efficient subpixel image registration algorithms,"
           Optics Letters 33, 156-158 (2008). DOI:10.1364/OL.33.000156
    """
    positions = np.asarray(positions, dtype=np.int64)
    shape = np.minimum(patch, scores.shape)

    start = np.clip(
        box_origin(positions, anchor(shape)), 0, np.subtract(scores.shape, shape)
    )
    offset = np.subtract(positions, start)

    ups_size = int(np.ceil(factor * 1.5))
    dftshift = np.floor(ups_size / 2.0)
    samples = np.arange(ups_size) - dftshift
    frequencies = [2j * np.pi * np.fft.fftfreq(n, factor) for n in shape]

    refined = np.zeros(positions.shape, dtype=np.float32)
    values = np.zeros(positions.shape[0], dtype=np.float32)
    for lo in range(0, positions.shape[0], batch):
        hi = min(lo + batch, positions.shape[0])
        data, _ = read_boxes(scores, start[lo:hi], shape, dtype=scores.dtype)

        # Zero-fill unobserved samples only in the interpolation patch.
        np.copyto(data, 0, where=~np.isfinite(data))
        data = np.fft.fftn(data, axes=tuple(range(1, data.ndim))).astype(np.complex64)

        for axis in reversed(range(positions.shape[1])):
            shifts = samples + factor * offset[lo:hi, axis, None]
            kernel = np.exp(shifts[..., None] * frequencies[axis]).astype(np.complex64)
            data = np.einsum("nuk,n...k->nu...", kernel, data)

        # The largest value and not the largest modulus, scores can be negative.
        data = data.real.reshape(hi - lo, -1)
        peak = data.argmax(axis=1)
        values[lo:hi] = data[np.arange(hi - lo), peak] / np.prod(shape)
        peak = np.stack(np.unravel_index(peak, (ups_size,) * positions.shape[1]), -1)
        refined[lo:hi] = np.divide(np.subtract(peak, dftshift), factor)

    return np.add(positions, refined), values


def _core_support(
    template: np.ndarray, mask: np.ndarray | None, mass_fraction: float = 0.85
) -> np.ndarray:
    """
    Voxels of the template core, positive ``mask`` values or else the densest
    voxels holding ``mass_fraction`` of the absolute density.
    """
    template = np.abs(template)
    support = template > 0 if mask is None else mask > 0
    if mask is None and support.any():
        values = np.sort(template[support])[::-1]
        index = np.searchsorted(np.cumsum(values), mass_fraction * values.sum())
        support = template >= values[min(int(index), values.size - 1)]
    return support


def _core_radius(template: np.ndarray, mask: np.ndarray | None) -> float:
    """
    Distance from the box center to the farthest core voxel, rounded up.

    Empty cores use half the longest box side.
    """
    coordinates = np.argwhere(_core_support(template, mask))
    if coordinates.size == 0:
        return float(np.ceil(np.divide(np.max(template.shape), 2)))
    center = np.asarray(anchor(template.shape))
    return float(np.ceil(np.linalg.norm(coordinates - center, axis=1).max()))


def _inscribed_radius(template: np.ndarray, mask: np.ndarray | None) -> float:
    """
    Distance from the box center to the nearest voxel outside the core, rounded down.

    Two particles that do not overlap are at least twice this apart in any pair of
    orientations, so excluding within it never removes a true neighbour.
    """
    support = _core_support(template, mask)
    center = np.asarray(anchor(template.shape))
    outside = np.argwhere(~support)

    # Beyond the box is outside too.
    faces = np.minimum(center + 1, np.subtract(template.shape, center)).min()
    if outside.size == 0:
        return float(faces)
    nearest = np.linalg.norm(outside - center, axis=1).min()
    return float(np.floor(min(nearest, faces)))


def _device_volume(scores: np.ndarray):
    """Batch ``scores`` for a reducer, letting JAX reuse the buffer when possible."""
    import jax

    return jax.device_put(np.asarray(scores, dtype=np.float32)[None])


def call_peaks(
    args: argparse.Namespace,
    scores: _Merged,
    template_mask: np.ndarray,
    budget: int | None = None,
) -> tuple[np.ndarray, ...]:
    """Positions, scores, rotation indices and inputs of the peaks in ``scores``."""
    import jax
    import jax.numpy as jnp

    from ..core.reducer import (
        max_filter_peaks,
        recursive_masking_peaks,
    )

    factories = {
        "max_filter": max_filter_peaks,
        "recursive_masking": recursive_masking_peaks,
    }
    kind = PEAK_CALLERS[args.peak_caller]
    d, edge = max(int(args.min_distance), 1), int(args.min_boundary_distance)

    kwargs = {
        "k": int(args.n_peaks),
        "min_distance": d,
        "min_score": args.min_score,
        "max_score": args.max_score,
        "exact": True,
    }
    if kind == "recursive_masking":
        kwargs["mask"] = jnp.asarray(template_mask)
        kwargs["rotations"] = jnp.asarray(
            _rotation_table(scores.rotations, scores.ndim)
        )

    # A peak's mask can free a peak one mask width further.
    margin = max(template_mask.shape) if kind == "recursive_masking" else d
    block = scores.shape
    if budget is not None:
        block = _block_shape(scores.shape, margin, budget)

    # Rotation and input of every candidate.
    found, result = {}, None
    for core in tile(scores.shape, block):
        region = grow(core, margin, scores.shape)
        volume, index, entity = scores.read(region)

        # The edge distance is measured from the faces of the whole map.
        for axis, keep in enumerate(_inner(region, scores.shape, edge)):
            for band in (slice(0, keep.start), slice(keep.stop, None)):
                volume[(slice(None),) * axis + (band,)] = -np.inf
        if kind == "recursive_masking":
            kwargs["rotation_index"] = jnp.asarray(index)

        reducer = factories[kind](_identity_geometry(volume.shape), **kwargs)
        state = jax.jit(reducer.update)(
            reducer.init(), _device_volume(volume), None, jnp.zeros((1,), jnp.int32)
        )
        if result is None:
            result = reducer.allocate(state, scores.shape, None)

        start = tuple(r.start for r in region)
        state = _in_core(state, core, start)
        local = np.asarray(state.position)[np.asarray(state.score) > -np.inf]
        for p, r, e in zip(
            local + start, index[tuple(local.T)], entity[tuple(local.T)]
        ):
            found[tuple(p.tolist())] = (r, e)
        result = reducer.absorb(result, state, start)

    state = jax.jit(reducer.finalize)(result)
    keep = np.asarray(state.score) > -np.inf
    position, score = np.asarray(state.position)[keep], np.asarray(state.score)[keep]
    index, entity = (
        np.array([found[tuple(p.tolist())] for p in position], np.int32)
        .reshape(-1, 2)
        .T
    )

    if len(position) == kwargs["k"]:
        logger.warning("Found exactly --n-peaks peaks, so there may be more.")
    return position, score, index, entity


def _in_core(state: "PeakState", core: tuple[slice, ...], start: tuple[int, ...]):
    """``state`` without the peaks found in the margin around ``core``."""
    import jax.numpy as jnp

    lo = np.subtract([c.start for c in core], start)
    hi = np.subtract([c.stop for c in core], start)
    position = np.asarray(state.position)
    inside = np.all((position >= lo) & (position < hi), axis=-1)
    return replace(state, score=jnp.where(inside, state.score, -jnp.inf))


def main():
    _common.setup_logging()
    args = parse_args()
    _common.print_entry(logger)

    with ExitStack() as stack:
        try:
            scores = _Merged.open(stack, args.input_file, args.background_file)
            _pick(args, scores)
        except ValueError as error:
            logger.error(str(error))
            sys.exit(1)


def _source_name(path: str, warp_compatible: bool) -> str:
    """Tomogram name to write for a pick from ``path``."""
    if not warp_compatible:
        return basename(path)
    stem = _common.file_stem(path)
    return re.sub(r"_\d+(\.\d+)?(Apx|bin\d*|dose_filt)$", "", stem) + ".tomostar"


def _pick(args: argparse.Namespace, scores: _Merged) -> None:
    """Pick from the opened ``scores`` and write the particles."""
    import jax

    from ..core.types import Poses
    from ..io import Frame, PoseTable

    if scores.ndim != 3:
        logger.error(f"pick only supports 3D poses, got {scores.ndim}.")
        sys.exit(1)

    sources = [
        _common.MatchMetadata.from_result(result.metadata) for result in scores.results
    ]
    metadata = sources[-1]
    for path, source in zip(args.input_file, sources):
        if (
            source.source_shape != metadata.source_shape
            or source.crop_ratio != metadata.crop_ratio
            or not np.allclose(
                source.source_spacing, metadata.source_spacing, rtol=0, atol=1e-6
            )
        ):
            raise ValueError(f"{path} has a different original target grid.")

    # --fourier-crop scores are coarser than the target and template given to match.
    p, q = metadata.crop_ratio
    ratio = Fraction(p, q)
    source_spacing = metadata.source_spacing
    if args.search_mask:
        mask = _common.read_mapped(args.search_mask).data
        cropped = tuple(-(-n * q // p) for n in mask.shape)
        if scores.shape not in (mask.shape, cropped):
            logger.error(
                f"{args.search_mask} has shape {mask.shape}, expected {scores.shape}."
            )
            sys.exit(1)

        grid = [np.arange(n) for n in scores.shape]
        if mask.shape != scores.shape:
            # The voxels of the target grid that a cropped match scored.
            grid = [g * p // q for g in grid]

        scores.mask = lambda region: (
            mask[np.ix_(*(g[r] for g, r in zip(grid, region)))] != 0
        )

    template_mask_path = (
        args.template_mask
        if args.template_mask is not None
        else metadata.template_mask_path
    )

    template_path = (
        args.template if args.template is not None else metadata.template_path
    )
    if template_path is None:
        raise ValueError("The match result has no template path. Pass --template.")
    if not exists(template_path):
        logger.error(
            f"The template used is no longer at {template_path}. Pass its "
            "current location with --template."
        )
        sys.exit(1)

    template_density, _ = _common.load_template(template_path, source_spacing)
    mask_support = _common.load_mask(template_density, template_mask_path)

    template_density, mask_support = _common.fourier_crop_template(
        template_density, mask_support, ratio
    )
    _common.print_density(
        "Scores",
        Frame(scores.shape, metadata.spacing, metadata.target_origin),
        logger,
        mask="provided" if args.search_mask else None,
    )
    _common.print_density(
        "Template",
        template_density,
        logger,
        mask="provided" if mask_support is not None else None,
    )
    template = template_density.data

    template_mask = mask_support
    if template_mask is None:
        template_mask = np.ones(template.shape, dtype=np.float32)

    # The score grid's spacing, which --fourier-crop coarsens.
    spacing = float(np.mean(metadata.spacing))

    radius = None
    if args.exclusion_radius is not None:
        args.min_distance = int(
            round(float(_common.to_voxels(args.exclusion_radius, spacing)))
        )
    elif args.min_distance is None:
        args.min_distance = _inscribed_radius(template, mask_support)

    if args.edge_distance is not None:
        edge = _common.to_voxels(args.edge_distance, spacing)
        args.min_boundary_distance = int(round(float(edge)))
    elif args.min_boundary_distance is None:
        args.min_boundary_distance = 0
        if args.mask_edges:
            if radius is None:
                radius = _core_radius(template, mask_support)
            args.min_boundary_distance = radius

    # Match's default --memory-scaling.
    budget, _ = _common.memory_budget(jax.devices()[:1], 0.85)
    edge = int(args.min_boundary_distance)
    scored = scores.statistics(_block_shape(scores.shape, 0, budget), edge)

    # The max-merge is only fair if the score scales agree.
    if len(args.input_file) > 1:
        inputs = {}
        for i, path in enumerate(args.input_file):
            note = f"{scores.wins[i]:.1%} of voxels"
            if scores.wins[i]:
                note += f", best {scores.best[i]:.3f}"
            inputs[i + 1] = f"{path} ({note})"
        _common.print_block(name="Inputs", data=inputs, logger=logger)

    if args.background_file:
        _common.print_block(
            name="Background Inputs",
            data={i: k for i, k in enumerate(args.background_file, start=1)},
            logger=logger,
        )

    derived = ""
    if args.n_false_positives is not None:
        minimum_score = minimum_score_from_fp(
            np.sqrt(scores.mean_square),
            scored * len(scores.rotations),
            args.n_false_positives,
        )

        if args.min_score is None or args.min_score <= minimum_score:
            args.min_score = minimum_score
            derived = f" (--n-fp {args.n_false_positives:g})"

    # Oversampling by the crop recovers the grid of the target given to match.
    if args.peak_oversampling is None and ratio != 1:
        args.peak_oversampling = float(ratio)

    distance = max(int(args.min_distance), 1)
    picking = {
        "Peak Caller": args.peak_caller,
        "Exclusion Radius": f"{distance * spacing:.4g} Å "
        f"({distance} voxel{'s' if distance != 1 else ''})",
        "Edge Distance": f"{edge * spacing:.4g} Å "
        f"({edge} voxel{'s' if edge != 1 else ''})",
        "Minimum Score": (
            f"{args.min_score:.4g}{derived}" if args.min_score is not None else "none"
        ),
        "Maximum Score": args.max_score,
        "Maximum Peaks": args.n_peaks,
        "Peak Oversampling": f"{args.peak_oversampling or 1:g}",
    }
    _common.print_block(
        name="Picking",
        data={key: value for key, value in picking.items() if value is not None},
        logger=logger,
    )

    translations, peak_scores, index, entity = call_peaks(
        args, scores, template_mask, budget
    )
    if len(translations) == 0:
        logger.warning("No peaks found. Try a lower --min-score.")
    peak_rotations = _rotation_table(scores.rotations, template.ndim)[index]

    # Oversampling follows peak calling, as the --n-fp cutoff models grid samples.
    if args.peak_oversampling is not None and len(translations):
        translations, peak_scores = _oversample_peaks(
            scores, np.rint(translations).astype(int), args.peak_oversampling
        )
    centered = args.output_format == "relion5"
    target_column = "_rlnTomoName" if centered else "_rlnMicrographName"
    source_names = np.asarray(
        [
            _source_name(source.target_path, args.warp_compatible_names)
            for source in sources
        ]
    )

    pose_table = PoseTable(
        poses=Poses(rotation=peak_rotations, translation=translations),
        columns={
            target_column: source_names[entity],
            "_pytmeScore": np.asarray(peak_scores, dtype=np.float32),
            "_rlnClassNumber": entity.astype(int) + 1,
        },
        frame=Frame(scores.shape, metadata.spacing, metadata.target_origin),
    )

    # Other tools read voxels as those of the target given to match.
    if ratio != 1:
        source = Frame(metadata.source_shape, source_spacing, metadata.target_origin)
        pose_table = pose_table.rescale(source)

    if centered:
        pose_table = pose_table.to_centered_angstroms()

    pose_table.to_file(filename=args.output)

    n_peaks = len(pose_table)
    message = f"Picked {n_peaks} peak{'s' if n_peaks != 1 else ''}"
    if n_peaks:
        message += (
            f" (scores {pose_table.scores.min():.4g}–{pose_table.scores.max():.4g})"
        )
    logger.info("\n" + "-" * 80)
    logger.info(f"\n{message}.")
    names = ", Warp names" if args.warp_compatible_names else ""
    logger.info(f"Wrote {args.output} ({args.output_format}{names}).")


if __name__ == "__main__":
    main()
