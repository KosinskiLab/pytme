"""
``pytme utils check-wedge``, the tilt geometry checked against the tomogram.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import argparse
import itertools
import logging
import sys

import numpy as np

from ..utils.tile import tile
from . import _common

logger = logging.getLogger("tme.validate")

__all__ = ["get_parser", "main"]


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pytme utils check-wedge",
        description="Check the tilt geometry against the tomogram.",
        formatter_class=_common.HelpFormatter,
    )
    parser.add_argument(
        "-m", "--target", type=_common.existing_file, required=True, help="Tomogram."
    )
    parser.add_argument(
        "--tilt-file",
        nargs="+",
        required=True,
        help="Tilt metadata as passed to pytme match.",
    )
    parser.add_argument(
        "--wedge-axes",
        type=_common.check_wedge_axes,
        default="2,0",
        help="Beam axis, then the axis it tilts toward, as in pytme match.",
    )
    parser.add_argument(
        "--patch-size", type=int, default=64, help="Patch edge length in voxels."
    )
    return parser


def _patches(data: np.ndarray, patch_size: int, max_patches: int):
    """Log power spectra of non-overlapping Hann-windowed patches."""
    from ..filters.whitening import _hann_window

    shape = (patch_size,) * data.ndim
    slices = tile(data.shape, shape, aligned=True)
    if len(slices) > max_patches:
        index = np.random.default_rng(42).choice(len(slices), max_patches, False)
        slices = [slices[i] for i in np.sort(index)]

    window = _hann_window(shape)
    for sl in slices:
        patch = np.asarray(data[sl], dtype=np.float32)
        power = np.abs(np.fft.rfftn((patch - patch.mean()) * window)) ** 2
        yield np.log(np.fmax(power, 1e-12))


def fit_wedge(
    data: np.ndarray,
    angles: np.ndarray,
    patch_size: int = 64,
    max_patches: int = 256,
) -> tuple[tuple[int, int], int, float]:
    """
    Wedge axes and angle sign that best fit the power spectrum of ``data``.

    Returns ``(beam, sweep)``, the sign (+1 as given, -1 negated, 0 undecided)
    and its t statistic.
    """
    from ..filters.utils import frequency_magnitude
    from ..filters.whitening import _sampling_weight

    angles = np.asarray(angles, dtype=float)
    patch_size = int(min(patch_size, *data.shape)) // 2 * 2
    shape = (patch_size,) * data.ndim

    def wedge(axes: tuple[int, int], sign: int) -> np.ndarray:
        geometry = _common.geometry_from_wedge_axes(axes, sign * angles)
        return _sampling_weight(shape, geometry) > 0.5

    mean = sum(_patches(data, patch_size, max_patches))

    # Without the radial falloff only the shape of the sampled region counts.
    radius = frequency_magnitude(shape=shape, spacing=1.0, real=True)
    shell = np.floor(radius * patch_size).astype(int)
    band = (radius > 0.05) & (radius < 0.45)
    totals = np.bincount(shell[band], mean[band], minlength=shell.max() + 1)
    counts = np.bincount(shell[band], minlength=shell.max() + 1)
    residual = mean - (totals / np.maximum(counts, 1))[shell]

    def contrast(candidate: tuple[tuple[int, int], int]) -> float:
        inside = wedge(*candidate) & band
        return residual[inside].mean() - residual[band & ~inside].mean()

    candidates = itertools.product(itertools.permutations(range(data.ndim), 2), (1, -1))
    axes = max(candidates, key=contrast)[0]

    # Mirror images of each other, so the falloff cancels here too.
    stated, negated = wedge(axes, 1), wedge(axes, -1)
    only_stated, only_negated = stated & ~negated, negated & ~stated
    difference = np.asarray(
        [
            log[only_stated].mean() - log[only_negated].mean()
            for log in _patches(data, patch_size, max_patches)
        ]
        if only_stated.any()
        else []
    )
    if difference.size < 2:
        return axes, 0, 0.0

    t = difference.mean() / (difference.std(ddof=1) / np.sqrt(difference.size))
    return axes, int(np.sign(t)) if abs(t) > 5 else 0, float(t)


def main():
    _common.setup_logging()
    args = get_parser().parse_args()

    _common.print_entry(logger)

    target = _common.read_mapped(args.target)
    _common.print_density("Target", target, logger)

    tilt_series = _common.load_tilt_series(args.tilt_file)
    if tilt_series is None or tilt_series.geometry is None:
        logger.error("--tilt-file states no tilt angles.")
        sys.exit(1)

    angles = tilt_series.geometry.tilt_angles()
    _common.print_block(
        name="Tilt Series",
        data={
            "Tilt Files": ", ".join(args.tilt_file),
            "Tilts": angles.size,
            "Tilt Range": f"{angles.min():.2f} to {angles.max():.2f} deg",
        },
        logger=logger,
    )

    axes, sign, t = fit_wedge(target.data, angles, args.patch_size)
    best, given = "{},{}".format(*axes), "{},{}".format(*args.wedge_axes)
    if best != given:
        logger.warning(f"Use --wedge-axes {best} instead of {given}.")
    else:
        logger.info(f"--wedge-axes {given} fits.")

    if sign == -1:
        logger.warning(
            f"Negated tilt angles fit (t = {t:.1f}), see the conventions guide."
        )
    else:
        logger.info(
            f"{'Tilt angles fit' if sign else 'Angle sign undecided'} (t = {t:.1f})."
        )


if __name__ == "__main__":
    main()
