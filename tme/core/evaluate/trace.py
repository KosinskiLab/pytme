"""
Inspect and restructure traced functions.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from jax.extend.core import Literal

__all__ = ["reads", "unrolled", "varies"]


def reads(fn: Callable, args: tuple, index: int) -> bool:
    """
    Whether an output of ``fn`` may depend on the selected input.

    Parameters
    ----------
    fn : callable
        Function to trace.
    args : tuple
        Example inputs or abstract shape and dtype specifications.
    index : int
        Index into the flattened input leaves, rather than positional arguments.

    Returns
    -------
    bool
        Whether the selected input may contribute to an output.

    Notes
    -----
    Dependencies are tracked backward through the traced operations.
    When an output of a nested call is needed, all its inputs are considered
    needed. Algebraic cancellations are not detected.
    """
    jaxpr = jax.make_jaxpr(fn)(*args).jaxpr
    needed = list(jaxpr.outvars)

    for equation in reversed(jaxpr.eqns):
        if any(var in needed for var in equation.outvars):
            needed.extend(equation.invars)

    return jaxpr.invars[index] in needed


def varies(fn: Callable, args: tuple) -> tuple[bool, ...]:
    """
    Whether each output of ``fn`` may depend on an input.

    Parameters
    ----------
    fn : callable
        Function to trace.
    args : tuple
        Example inputs or abstract shape and dtype specifications.

    Returns
    -------
    tuple of bool
        One entry per flattened output leaf, False for a constant.
    """
    jaxpr = jax.make_jaxpr(fn)(*args).jaxpr
    reached = set(jaxpr.invars)
    for equation in jaxpr.eqns:
        inputs = (var for var in equation.invars if not isinstance(var, Literal))
        if any(var in reached for var in inputs):
            reached.update(equation.outvars)
    return tuple(
        not isinstance(var, Literal) and var in reached for var in jaxpr.outvars
    )


def unrolled(fn: Callable, batch: Any) -> Any:
    """
    ``jax.vmap(fn)`` as one call per element.

    Parameters
    ----------
    fn : callable
        Function of the unpacked elements of ``batch``.
    batch : tuple
        Arguments of ``fn`` with a leading batch axis on every leaf.

    Returns
    -------
    pytree
        Outputs of ``fn`` stacked leaf by leaf along a leading axis.
    """
    size = jax.tree.leaves(batch)[0].shape[0]
    out = [fn(*jax.tree.map(lambda leaf: leaf[i], batch)) for i in range(size)]
    return jax.tree.map(lambda *leaves: jnp.stack(leaves), *out)
