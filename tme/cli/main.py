"""
``pytme`` general entrypoint.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import argparse
import importlib
import logging
import sys

logger = logging.getLogger("tme.cli")

__all__ = ["get_parser", "main"]

_SUBCOMMANDS = {
    "template": {
        "module": "tme.cli.template",
        "help": "Create templates for matching.",
    },
    "mask": {
        "module": "tme.cli.mask",
        "help": "Build masks for matching.",
    },
    "match": {
        "module": "tme.cli.match",
        "help": "Run template matching.",
    },
    "pick": {
        "module": "tme.cli.pick",
        "help": "Extract picks from match results.",
    },
    "refine": {
        "module": "tme.cli.refine",
        "help": "Refine poses locally against the target.",
    },
    "batch": {
        "module": "tme.cli.batch",
        "help": "Run batches of 'match', 'pick' or 'refine' jobs.",
    },
    "utils": {
        "module": "tme.cli.utils",
        "help": "Auxiliary processing tools.",
    },
}

_DROPPED = {
    "gui": "The interactive GUI is out of scope for pytme 1.0.",
}
_RENAMED = {"postprocess": "pick"}


def _versions() -> str:
    """Versions of what pytme runs on, read without importing jax."""
    from importlib.metadata import PackageNotFoundError
    from importlib.metadata import version as installed
    from platform import python_version

    parts = []
    for name in ("jax", "jaxlib"):
        try:
            parts.append(f"{name} {installed(name)}")
        except PackageNotFoundError:
            parts.append(f"{name} missing")
    return ", ".join([*parts, f"Python {python_version()}"])


def get_parser() -> argparse.ArgumentParser:
    from ._common import version

    # Raw, so the version keeps its second line.
    parser = argparse.ArgumentParser(
        prog="pytme",
        description="Fast and accurate template matching.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {version()}\n{_versions()}"
    )

    subparsers = parser.add_subparsers(
        dest="subcommand", metavar="{" + ",".join(_SUBCOMMANDS) + "}"
    )
    for name, info in _SUBCOMMANDS.items():
        subparsers.add_parser(name, help=info["help"], add_help=False)
    for name in (*_DROPPED, *_RENAMED):
        subparsers.add_parser(name, add_help=False)

    return parser


def main(argv: list[str] | None = None):
    parser = get_parser()
    args, remaining = parser.parse_known_args(argv)

    if args.subcommand is None:
        parser.print_help()
        sys.exit(0)

    if args.subcommand in _DROPPED or args.subcommand in _RENAMED:
        from ._common import setup_logging

        setup_logging()
        renamed = _RENAMED.get(args.subcommand)
        reason = (
            f"was RENAMED in version 1.0. Use pytme {renamed}."
            if renamed
            else _DROPPED[args.subcommand]
        )
        logger.error(f"pytme {args.subcommand}: {reason}")
        sys.exit(1)

    info = _SUBCOMMANDS[args.subcommand]
    sys.argv = [f"pytme {args.subcommand}"] + (remaining or ["--help"])

    module = importlib.import_module(info["module"])
    module.main()


if __name__ == "__main__":
    main()
