"""
``pytme utils export`` a matching result as volumes other tools can open.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import argparse
import logging
import sys

import numpy as np

from . import _common

logger = logging.getLogger("tme.export")

__all__ = ["get_parser", "main"]


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pytme utils export",
        description="Export matching results as MRC volumes.",
        formatter_class=_common.HelpFormatter,
    )
    parser.add_argument(
        "-i",
        "--input",
        type=_common.existing_file,
        required=True,
        help="pytme match result to export.",
    )
    parser.add_argument(
        "-o",
        "--output-prefix",
        type=str,
        default=None,
        help="Output prefix for _scores.mrc, _angles.mrc and _angles.csv "
        "(default: input basename).",
    )
    parser.add_argument(
        "--scores-only",
        action="store_true",
        help="Write only the score volume.",
    )
    return parser


def _angle_table(rotations: np.ndarray) -> str:
    """CSV table of ``rotations`` as ZYZ Euler angles in degrees."""
    from ..rotations import euler_from_matrix

    angles = np.atleast_2d(euler_from_matrix(rotations, seq="ZYZ"))

    lines = ["index,rot,tilt,psi"]
    for index, (rot, tilt, psi) in enumerate(angles):
        lines.append(f"{index},{rot:.4f},{tilt:.4f},{psi:.4f}")
    return "\n".join(lines) + "\n"


def parse_args(
    argv: list[str] | None = None, *, parser: argparse.ArgumentParser | None = None
) -> argparse.Namespace:
    parser = get_parser() if parser is None else parser
    args = parser.parse_args(argv)
    if args.output_prefix is None:
        args.output_prefix = _common.file_stem(args.input)
    return args


def main():
    _common.setup_logging()
    args = parse_args()

    from ..io import Density
    from ..io.serialize import deserialize

    _common.print_entry(logger)

    # The loader stays open, so the datasets below are read where they are used.
    with deserialize(args.input) as loader:
        data = loader.value
        if not _common.is_score_volume(data):
            logger.error(f"{args.input} holds no score volume to export.")
            sys.exit(1)

        scores, rotations = data.scores, data.rotations
        if scores.ndim != 3:
            logger.error(f"export only supports 3D results, got {scores.ndim}D.")
            sys.exit(1)

        origin = np.asarray(data.metadata.target_origin)
        spacing = np.asarray(data.metadata.spacing)
        _common.ensure_directory(args.output_prefix)

        # Avoid propagating our -inf convention to other tools.
        display = np.nan_to_num(
            np.asarray(scores, dtype=np.float32),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        density = Density(display, origin, spacing)
        _common.print_density("Input", density, logger)
        density.to_file(f"{args.output_prefix}_scores.mrc")

        written = {"Scores": f"{args.output_prefix}_scores.mrc"}
        if not args.scores_only:
            index_volume = np.asarray(data.rotation_index, dtype=np.float32)
            Density(index_volume, origin, spacing).to_file(
                f"{args.output_prefix}_angles.mrc"
            )
            with open(
                f"{args.output_prefix}_angles.csv", mode="w", encoding="utf-8"
            ) as fh:
                fh.write(_angle_table(rotations))

            written["Angles"] = f"{args.output_prefix}_angles.mrc"
            written["Angle Table"] = f"{args.output_prefix}_angles.csv"

        _common.print_block(
            name="Export",
            data={
                "Origin": _common.format_quantity(origin, "Å"),
                "Rotations": len(rotations),
                **written,
            },
            logger=logger,
        )


if __name__ == "__main__":
    main()
