"""
Python Template Matching Engine.

Worked examples of the Python API are in docs/guide/build-with-pytme.rst
and at https://kosinskilab.github.io/pytme/guide/build-with-pytme.html.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import logging

__all__ = ["version"]

logging.getLogger(__name__).addHandler(logging.NullHandler())


def version() -> str:
    """Installed version of pytme, ``unknown`` if it is not installed."""
    from importlib.metadata import PackageNotFoundError
    from importlib.metadata import version as _package_version

    try:
        return _package_version("pytme")
    except PackageNotFoundError:
        return "unknown"
