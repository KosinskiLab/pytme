"""
``pytme utils average`` densities from a set of picked particles.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import argparse
import logging
import sys
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from ..core.geometry import anchor
from ..runtime.reader import box_origin, read_box
from ..utils.tile import clip_box
from . import _common

if TYPE_CHECKING:
    from ..io import Density, PoseTable

logger = logging.getLogger("tme.average")

__all__ = ["get_parser", "main"]


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pytme utils average",
        description="Average particles at their picked positions and orientations.",
        formatter_class=_common.HelpFormatter,
    )

    io_group = parser.add_argument_group("Input / Output")
    io_group.add_argument(
        "--targets",
        "-t",
        "--tomograms",
        dest="targets",
        nargs="+",
        type=_common.existing_file,
        required=True,
        action=_common.RenamedAction,
        deprecated=["--tomograms"],
        help="Tomograms, paired with --poses by position.",
    )
    io_group.add_argument(
        "--poses",
        "--orientations",
        action=_common.RenamedAction,
        nargs="+",
        type=_common.existing_file,
        required=True,
        help="STAR files of poses from pytme pick or refine, one per tomogram.",
    )
    io_group.add_argument(
        "-b",
        "--box-size",
        type=_common.check_bounded_dtype(int, 1),
        required=True,
        help="Edge length of the averaging box in voxels.",
    )
    io_group.add_argument(
        "-o",
        "--output",
        default="average.mrc",
        help="Output path.",
    )

    proc_group = parser.add_argument_group("Processing")
    proc_group.add_argument(
        "--coordinate-scale",
        "--scale",
        dest="coordinate_scale",
        type=_common.check_positive,
        default=1.0,
        action=_common.RenamedAction,
        help="Factor applied to particle centers in voxels before extraction. "
        "STAR files written by pytme are rescaled to the tomogram automatically.",
    )
    proc_group.add_argument(
        "--invert-target-contrast",
        action="store_true",
        help="Negate the average, for tomograms where protein is dark.",
    )
    return parser


def accumulate(
    out: np.ndarray,
    data: np.ndarray,
    pose_table: "PoseTable",
) -> int:
    """
    Add every particle of ``pose_table`` to ``out``, rotated into a common frame.

    Parameters
    ----------
    out : np.ndarray
        Accumulator, modified in place. Its shape is the extraction box.
    data : np.ndarray
        Volume the particles are extracted from.
    pose_table : :py:class:`~tme.io.pose_table.PoseTable`
        Particle poses.

    Returns
    -------
    int
        Number of particles added, leaving out those entirely outside ``data``.
    """
    from ..io import Density

    shape, added = tuple(out.shape), 0
    origins = box_origin(pose_table.translations, anchor(shape))
    for origin, rotation in zip(origins, pose_table.poses.rotation):
        box, inside = read_box(data, origin, shape, dtype=np.float64)
        region = (...,) if inside else clip_box(origin, shape, data.shape)[1]
        values = box[region]
        if not values.size:
            continue

        normalized, added = np.zeros_like(box), added + 1
        std = values.std()
        if std > 0:
            normalized[region] = (values - values.mean()) / std

        # Transpose maps back into global reference frame.
        matrix = rotation.T
        rotated = Density(normalized).rigid_transform(matrix, order=1).data
        np.add(out, rotated, out=out)
    return added


def average(
    tomograms: Sequence[str],
    pose_files: Sequence[str],
    box_size: int,
    scale: float = 1.0,
    invert_target: bool = False,
) -> "Density":
    """
    Average standardized particles of all tomograms, at voxel precision.

    Parameters
    ----------
    tomograms : sequence of str
        Paths to the tomograms, paired with ``pose_files`` by position.
    pose_files : sequence of str
        Paths to the files holding particle coordinates and Euler angles.
    box_size : int
        Edge length of the averaging box in voxels.
    scale : float, optional
        Multiplier on particle coordinates, for picks made at a different binning.
        Defaults to 1.
    invert_target : bool, optional
        Negate the average. Defaults to False.

    Returns
    -------
    Density
        The average, sampled at the first tomogram's spacing.

    Raises
    ------
    ValueError
        If the inputs are not paired, or if no particles were supplied.
    """
    from ..io import Density, Frame, PoseTable

    if len(tomograms) != len(pose_files):
        raise ValueError("Provide one pose file per tomogram.")

    # Accumulated in place, so out stays a bare array until the average is complete.
    out, spacing, total = None, None, 0
    for index, (tomo_path, pose_path) in enumerate(zip(tomograms, pose_files), start=1):
        tomo = _common.read_mapped(tomo_path)
        name = "Target" if len(tomograms) == 1 else f"Target {index}"
        _common.print_density(name, tomo, logger)
        particles = PoseTable.from_file(pose_path)
        frame = Frame(tomo.shape, tomo.spacing, tomo.origin)
        particles = _common.pose_table_on(particles, frame, pose_path, logger, scale)

        if out is None:
            out = np.zeros((int(box_size),) * tomo.data.ndim, dtype=np.float32)
            spacing = tomo.spacing

        total += accumulate(out, tomo.data, particles)

    if total == 0:
        raise ValueError("No particle box overlaps its tomogram.")

    out /= total
    if invert_target:
        out = -out
    return Density(out, spacing=spacing, origin=0.0)


def parse_args(
    argv: list[str] | None = None, *, parser: argparse.ArgumentParser | None = None
) -> argparse.Namespace:
    parser = get_parser() if parser is None else parser
    args = parser.parse_args(argv)
    if len(args.targets) != len(args.poses):
        parser.error("Provide one star file per tomogram.")
    return args


def main():
    _common.setup_logging()
    args = parse_args()
    _common.print_entry(logger)

    try:
        d = average(
            tomograms=args.targets,
            pose_files=args.poses,
            box_size=args.box_size,
            scale=args.coordinate_scale,
            invert_target=args.invert_target_contrast,
        )
    except ValueError as error:
        logger.error(str(error))
        sys.exit(1)

    _common.ensure_directory(args.output)

    _common.print_density("Average", d, logger)
    d.replace(data=np.asarray(d.data, dtype=np.float32)).to_file(args.output)
    logger.info(f"Wrote average to {args.output}")


if __name__ == "__main__":
    main()
