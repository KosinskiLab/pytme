"""
Introspection of jitted programs.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager

import jax

__all__ = ["TraceCount", "count_traces"]


class TraceCount:
    """
    Number of traces a jitted function has performed.

    Attributes
    ----------
    n : int
        Traces performed since the block was entered, frozen when it exits.
    """

    def __init__(self, fn: Callable):
        self._fn = fn
        self._initial = fn._cache_size()
        self._final = None

    @property
    def n(self) -> int:
        if self._final is None:
            return self._fn._cache_size() - self._initial
        return self._final

    def _freeze(self) -> None:
        self._final = self.n


@contextmanager
def count_traces(fn: Callable) -> Iterator[TraceCount]:
    """
    Count the traces ``fn`` performs inside the block.

    Parameters
    ----------
    fn : callable
        A ``jax.jit`` wrapped function.

    Yields
    ------
    TraceCount

    Raises
    ------
    TypeError
        If ``fn`` was not wrapped by ``jax.jit``.
    """
    if not hasattr(fn, "clear_cache") or not hasattr(fn, "_cache_size"):
        raise TypeError("count_traces needs a jax.jit wrapped function.")

    # Shared cache can evict fn's entry mid-block.
    jax.clear_caches()

    # JIT wrapper may retain cache after eviction from shared cache.
    fn.clear_cache()

    counter = TraceCount(fn)
    try:
        yield counter
    finally:
        counter._freeze()
