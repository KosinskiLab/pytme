"""
Scoped caches for intermediates.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache, wraps
from threading import RLock

__all__ = ["construction_cache"]


class _ConstructionCache:
    """Ordinary ``lru_cache`` wrappers owned by one evaluation scope."""

    def __init__(self) -> None:
        self._functions: dict[object, Callable] = {}
        self._lock = RLock()

    def call(
        self,
        namespace: object,
        function: Callable,
        maxsize: int,
        *args,
        **kwargs,
    ):
        """Call ``function`` through this scope's LRU for ``namespace``."""
        with self._lock:
            cached = self._functions.get(namespace)
            if cached is None:
                cached = lru_cache(maxsize=maxsize)(function)
                self._functions[namespace] = cached
        return cached(*args, **kwargs)

    def clear(self) -> None:
        """Drop every reference held by this scope."""
        with self._lock:
            for cached in self._functions.values():
                cached.cache_clear()
            self._functions.clear()


_ACTIVE: ContextVar[_ConstructionCache | None] = ContextVar(
    "pytme_filter_construction_cache", default=None
)


@contextmanager
def construction_cache(enabled: bool = True) -> Iterator[None]:
    """
    Reuse filter-construction intermediates for the duration of the block.

    Outside this context nothing is cached. ``enabled=False`` suspends an
    enclosing cache. The cache is cleared on exit.
    """
    cache = _ConstructionCache() if enabled else None
    token = _ACTIVE.set(cache)
    try:
        yield
    finally:
        if cache is not None:
            cache.clear()
        _ACTIVE.reset(token)


def _cached_intermediate(maxsize: int) -> Callable:
    """Memoise a host-side construction function only inside an active scope."""
    if maxsize < 1:
        raise ValueError("A construction cache needs a positive maxsize.")

    def decorate(function: Callable) -> Callable:
        namespace = object()

        @wraps(function)
        def wrapped(*args, **kwargs):
            cache = _ACTIVE.get()
            if cache is None:
                return function(*args, **kwargs)

            return cache.call(namespace, function, maxsize, *args, **kwargs)

        return wrapped

    return decorate
