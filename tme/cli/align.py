"""
``pytme utils align`` a template back into its target.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import argparse
import logging
import sys
from os.path import splitext

import numpy as np

from ..core.geometry import anchor as geometry_anchor
from . import _common

logger = logging.getLogger("tme.align")

__all__ = ["get_parser", "main"]


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pytme utils align",
        description="Place a template into its target using given poses.",
        formatter_class=_common.HelpFormatter,
    )
    parser.add_argument(
        "--poses",
        "--orientations",
        action=_common.RenamedAction,
        type=_common.existing_file,
        required=True,
        help="STAR file of poses from pytme pick or refine.",
    )
    parser.add_argument(
        "-i",
        "--template",
        type=_common.existing_file,
        required=True,
        help="Template the poses were found with, as a density or an atomic model "
        "(PDB, mmCIF, GRO).",
    )
    parser.add_argument(
        "-o",
        "--output-prefix",
        type=str,
        default=None,
        help="Output prefix, the pose file basename in the working directory by "
        "default. Writes one file per pose, suffixed with its index.",
    )
    return parser


def parse_args(
    argv: list[str] | None = None, *, parser: argparse.ArgumentParser | None = None
) -> argparse.Namespace:
    parser = get_parser() if parser is None else parser
    args = parser.parse_args(argv)
    if args.output_prefix is None:
        args.output_prefix = _common.file_stem(args.poses)
    return args


def main():
    _common.setup_logging()
    args = parse_args()

    from ..io import PoseTable
    from ..io._files import strip_gz

    _common.ensure_directory(args.output_prefix)
    _common.print_entry(logger)

    pose_table = PoseTable.from_file(args.poses)
    if not len(pose_table.translations):
        logger.error(f"{args.poses} contains no poses.")
        sys.exit(1)

    frame = pose_table.frame
    if frame is None:
        logger.error(
            f"{args.poses} has no data_pytme block recording its target. "
            "Rewrite it with pytme pick or pytme refine."
        )
        sys.exit(1)

    spacing = np.asarray(frame.spacing, dtype=float)
    target_origin = np.asarray(frame.origin, dtype=float)
    poses = pose_table.to_voxels().poses
    translations = poses.translation

    template, structure = _common.load_template(args.template, spacing)
    _common.print_density("Template", template, logger)

    _common.print_block(
        name="Alignment",
        data={
            "Poses": len(translations),
            "Target Origin": _common.format_quantity(target_origin, "Å"),
        },
        logger=logger,
    )

    _, ext = splitext(strip_gz(args.template))
    anchor = geometry_anchor(template.shape)
    structure_com = None if structure is None else structure.center_of_mass()
    for index, (translation, rotation) in enumerate(zip(translations, poses.rotation)):
        placement = np.add(target_origin, np.multiply(translation, spacing))
        if structure is None:
            out = template.rigid_transform(rotation=rotation)
            origin = np.subtract(placement, np.multiply(anchor, template.spacing))
            out = out.replace(origin=tuple(origin))
        else:
            out = structure.rigid_transform(
                translation=np.subtract(placement, structure_com),
                rotation=rotation,
            )
        out.to_file(f"{args.output_prefix}_{index}{ext}")

    logger.info("\n" + "-" * 80)
    logger.info(f"Wrote {len(translations)} files to {args.output_prefix}_*{ext}.")


if __name__ == "__main__":
    main()
