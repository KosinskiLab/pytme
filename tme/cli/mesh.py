"""
``pytme utils mesh`` a binary segmentation.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import argparse
import logging
from pathlib import Path

from . import _common

logger = logging.getLogger("tme.mesh")

__all__ = ["get_parser", "main"]


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pytme utils mesh",
        description="Build a surface mesh from a binary segmentation.",
        formatter_class=_common.HelpFormatter,
    )
    parser.add_argument(
        "-i",
        "--input",
        type=_common.existing_file,
        required=True,
        help="Binary segmentation in MRC; gzip supported.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default=None,
        help="Output OBJ mesh (default: input basename + .obj).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Density level defining the mesh surface.",
    )
    parser.add_argument(
        "--smoothing",
        type=int,
        default=10,
        help="Taubin smoothing iterations (0 disables smoothing).",
    )
    parser.add_argument(
        "--simplify",
        type=float,
        default=8.0,
        help="Reduce triangle count by this factor (1 or less disables simplification).",
    )
    return parser


def parse_args(
    argv: list[str] | None = None, *, parser: argparse.ArgumentParser | None = None
) -> argparse.Namespace:
    parser = get_parser() if parser is None else parser
    args = parser.parse_args(argv)
    if args.output is None:
        args.output = f"{_common.file_stem(args.input)}.obj"
    return args


def main():
    _common.setup_logging()
    args = parse_args()

    from ..io import Density
    from ..utils.mesh import _require_open3d, marching_cubes

    _common.print_entry(logger)

    o3d = _require_open3d()
    density = Density.from_file(args.input)
    _common.print_density("Input", density, logger)

    logger.info("Marching cubes at threshold %.3f", args.threshold)
    mesh = marching_cubes(
        density,
        threshold=args.threshold,
        smoothing_iterations=args.smoothing,
        simplify=args.simplify,
    )

    output = Path(args.output)
    if output.suffix.lower() != ".obj":
        output = output.with_suffix(".obj")
    _common.ensure_directory(output)
    mesh.triangle_normals.clear()
    if not o3d.io.write_triangle_mesh(str(output), mesh):
        raise OSError(f"open3d failed to write mesh to {output}")

    logger.info(
        "Wrote %d vertices and %d faces to %s",
        len(mesh.vertices),
        len(mesh.triangles),
        output,
    )


if __name__ == "__main__":
    main()
