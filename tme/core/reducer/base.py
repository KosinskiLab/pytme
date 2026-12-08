"""
Interface of a reduction over a stream of score volumes.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from collections.abc import Callable
from functools import lru_cache, wraps
from typing import Any, NamedTuple

__all__ = ["Reducer", "ReducerFactory", "State", "cached_factory"]


#: Reducer-specific state carried between updates or returned as the result.
State = Any


class Reducer(NamedTuple):
    """
    Fold of a stream of score volumes into a result.

    A factory whose ``update`` needs the chunk origin, such as :func:`~tme.core.reducer.aggregation.constrained`,
    declares an optional ``origin`` parameter and :func:`~tme.runtime.match.run`
    builds it once per chunk.

    Attributes
    ----------
    init : callable
        ``() -> state``, the empty state a fold starts from.
    update : callable
        ``(state, scores, rotations, base_index) -> state``, absorbing score volumes
        stacked along a leading rotation axis. ``base_index`` is the index of each volume
        in the caller's rotation table.
    finalize : callable
        ``state -> state``, run on device before a folded state is returned.
        Jittable.
    allocate : callable
        ``(like, shape, alloc) -> state``, the empty target-frame state chunks are
        absorbed into. Target-sized leaves come from ``alloc(name, shape, dtype,
        fill)``, dtypes from the finished chunk state ``like``. Reducers without
        target extent ignore ``shape`` and ``alloc``.
    absorb : callable
        ``(state, chunk, origin) -> state``, merging a finished chunk produced at
        ``origin`` into an :attr:`allocate` state, on the host in numpy. The runtime
        merges chunks in the order their results arrive.
        ``chunk`` may itself be an :attr:`allocate` state, when rotation groups merge.
    result : callable, optional
        ``(state, rotations) -> named tuple``, run on the host after every chunk is
        absorbed. Not jittable. Absent returns the state.
    pointwise : bool, optional
        Whether scores are only compared at the same translation. If so, ``update``
        gets unscaled scores and the keyword ``scale``, and ``finalize`` is called
        as ``(state, scale, null)``, where ``null`` is the maximum of the background
        over rotations. Either may be None. Defaults to False, which does not
        support a background.
    """

    init: Callable
    update: Callable
    finalize: Callable
    allocate: Callable
    absorb: Callable
    result: Callable | None = None
    pointwise: bool = False


#: Callable that builds a :class:`Reducer` from a chunk's
#: :class:`~tme.core.geometry.Geometry` and optionally its origin.
ReducerFactory = Callable[..., Reducer]


def _hashable(value: Any) -> bool:
    try:
        hash(value)
    except TypeError:
        return False
    return True


def cached_factory(build: Callable):
    """
    Memoise a reducer factory on its arguments.

    A :class:`Reducer` hashes by the identity of its closures, so returning the same
    object for equal arguments avoids recompiling. Calls with unhashable arguments
    are not cached.

    Parameters
    ----------
    build : callable
        Factory returning a ``Reducer``.

    Returns
    -------
    callable
    """
    # An order of magnitude above the configurations a process is expected to hold.
    cached = lru_cache(maxsize=64)(build)

    @wraps(build)
    def wrapper(*args, **kwargs):
        if all(map(_hashable, args)) and all(map(_hashable, kwargs.values())):
            return cached(*args, **kwargs)
        return build(*args, **kwargs)

    wrapper.cache_clear = cached.cache_clear
    return wrapper
