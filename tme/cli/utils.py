"""
``pytme utils``, the auxiliary tools.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import argparse
import importlib
import logging
import sys

logger = logging.getLogger("tme.cli")

__all__ = ["get_parser", "main"]

_UTILS_SUBCOMMANDS = {
    "average": {
        "module": "tme.cli.average",
        "help": "Create simple average from picks.",
    },
    "mesh": {
        "module": "tme.cli.mesh",
        "help": "Build a surface mesh from a segmentation.",
    },
    "export": {
        "module": "tme.cli.export",
        "help": "Write matching results as MRC for external viewers.",
    },
    "align": {
        "module": "tme.cli.align",
        "help": "Place a template into its target using refined poses.",
    },
    "check-wedge": {
        "module": "tme.cli.validate",
        "help": "Check the tilt geometry against the tomogram.",
    },
}

_DROPPED = {
    "evaluate": "Evaluating picks against ground truth was dropped in version 1.0.",
    "memory": "Estimating matching memory requirements was dropped in version 1.0.",
    "mask": "MOVED in version 1.0 to 'pytme mask', which now takes lengths in Å.",
}


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pytme utils",
        description="Utility commands.",
    )

    # Register dropped names to clarify what happened to them.
    subparsers = parser.add_subparsers(
        dest="util_command", metavar="{" + ",".join(_UTILS_SUBCOMMANDS) + "}"
    )
    for name, info in _UTILS_SUBCOMMANDS.items():
        subparsers.add_parser(name, help=info["help"], add_help=False)
    for name in _DROPPED:
        subparsers.add_parser(name, add_help=False)

    return parser


def main():
    parser = get_parser()
    args, remaining = parser.parse_known_args()

    if args.util_command is None:
        parser.print_help()
        sys.exit(0)

    if args.util_command in _DROPPED:
        from ._common import setup_logging

        setup_logging()
        logger.error(f"pytme utils {args.util_command}: {_DROPPED[args.util_command]}")
        sys.exit(1)

    info = _UTILS_SUBCOMMANDS[args.util_command]
    module = importlib.import_module(info["module"])

    sys.argv = [f"pytme utils {args.util_command}"] + (remaining or ["--help"])
    module.main()
