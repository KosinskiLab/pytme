"""
Cache root for on demand compilations.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import os
from pathlib import Path

__all__ = ["enabled", "root", "subdir"]

# The root to write under, and the opt out for everything written there.
_ROOT_ENV = "PYTME_CACHE_DIR"
_DISABLE_ENV = "PYTME_NO_COMPILE"


def enabled() -> bool:
    """Whether on-demand compilation is allowed, i.e. ``PYTME_NO_COMPILE`` is unset."""
    return not os.environ.get(_DISABLE_ENV)


def root() -> Path:
    """Cache root, ``PYTME_CACHE_DIR`` or ``$XDG_CACHE_HOME/pytme``."""
    override = os.environ.get(_ROOT_ENV)
    if override:
        return Path(override)
    base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "pytme"


def subdir(name: str) -> Path:
    """``root()/name``, without creating it."""
    return root() / name
