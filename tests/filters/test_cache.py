"""
Tests for the scoped construction cache.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import pytest

from tme.filters.cache import _cached_intermediate, construction_cache


def _counted(maxsize: int = 2):
    calls: list[int] = []

    @_cached_intermediate(maxsize=maxsize)
    def build(value: int):
        calls.append(value)
        return object()

    return build, calls


def test_construction_outside_scope_uncached():
    build, calls = _counted()

    first = build(1)
    second = build(1)

    assert first is not second
    assert calls == [1, 1]


def test_cache_scope_reuses_and_releases_values():
    build, calls = _counted()

    with construction_cache():
        first = build(1)
        assert build(1) is first

    assert build(1) is not first
    assert calls == [1, 1]


def test_disabled_scope_restores_outer_cache():
    build, calls = _counted()

    with construction_cache():
        outer = build(1)
        with construction_cache(enabled=False):
            assert build(1) is not build(1)
        assert build(1) is outer

    assert calls == [1, 1, 1]


def test_nested_cache_isolation():
    build, calls = _counted()

    with construction_cache():
        outer = build(1)
        with construction_cache():
            inner = build(1)
            assert build(1) is inner
        assert inner is not outer
        assert build(1) is outer

    assert calls == [1, 1]


def test_cache_capacity_per_function_lru():
    build, calls = _counted(maxsize=2)

    with construction_cache():
        build(1)
        build(2)
        build(1)  # Make 2 the least recently used entry.
        build(3)
        build(2)

    assert calls == [1, 2, 3, 2]


def test_cache_scope_cleans_up_after_exception():
    build, calls = _counted()

    with pytest.raises(RuntimeError):
        with construction_cache():
            build(1)
            raise RuntimeError("leave")

    build(1)
    assert calls == [1, 1]


def test_cache_size_requires_positive():
    with pytest.raises(ValueError):
        _cached_intermediate(maxsize=0)
