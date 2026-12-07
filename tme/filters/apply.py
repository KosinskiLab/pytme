"""
Application and evaluation of filter chains.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import logging
from collections.abc import Callable
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..core.geometry import rfft_shape
from ..core.transform import apply_filter
from .bandpass import BandPassReconstructed
from .cache import construction_cache
from .compose import Compose
from .utils import squared_frequencies

logger = logging.getLogger(__name__)

__all__ = ["apply_lowpass", "evaluate_filter", "stacked_filter"]


@partial(jax.jit, static_argnames=("shape",))
def _band_limit(data: Array, shape: tuple[int, ...]) -> Array:
    """Zero DC and frequencies beyond the Nyquist sphere."""
    squares = squared_frequencies(shape, real=True)
    inside = jnp.sqrt(sum(jnp.asarray(s) for s in squares)) <= 0.5
    data = data * inside
    return data.at[(0,) * data.ndim].set(0).astype(jnp.float32)


def stacked_filter(chain: Compose, shape: tuple[int, ...]) -> Callable[[dict], Array]:
    """
    Build a function that evaluates ``chain`` once per particle.

    Parameters
    ----------
    chain : Compose
        Filter chain.
    shape : tuple of int
        Real-space shape the filter is evaluated for.

    Returns
    -------
    callable
        ``stack(args)`` takes a pytree of chain arguments with a leading
        particle axis. For example, ``args["centered_position"]`` has shape
        ``(n, 3)``. The result is a float32 array on device with shape
        ``(n, *shape[:-1], shape[-1] // 2 + 1)``.
    """

    def one(row: dict) -> Array:
        # Particle-independent parts are evaluated once, at trace time.
        with jax.ensure_compile_time_eval():
            return evaluate_filter(chain, shape, **row)

    # ptxas 13.4+ miscompiles the vmapped scatter-add in
    # reconstruction._insert jax-ml/jax#40970.
    batched = jax.jit(lambda args: jax.lax.map(one, args))

    def stack(args: dict) -> Array:
        with construction_cache():
            try:
                return batched(jax.tree.map(jnp.asarray, args))
            except jax.errors.JAXTypeError as error:
                logger.warning(
                    "A filter in the chain does not trace, evaluating it once per "
                    "particle: %s",
                    error,
                )
                n = len(jax.tree.leaves(args)[0])
                rows = [one(jax.tree.map(lambda x: x[i], args)) for i in range(n)]
                return jnp.stack(rows)

    return stack


def evaluate_filter(
    chain: Compose | None,
    shape: tuple[int, ...],
    params: dict[int, dict] | None = None,
    **kwargs,
) -> Array | None:
    """
    Evaluate a filter chain on the ``rfftn`` grid of ``shape`` on device.

    Supports ``jit``, ``vmap`` and ``grad``.

    Parameters
    ----------
    chain : Compose, optional
        Filter chain. ``None`` or an empty chain means no filter.
    shape : tuple of int
        Real-space shape the filter is evaluated for.
    params : dict, optional
        Per filter overrides keyed by position in the chain. Values may be tracers.
    **kwargs : dict
        Arguments forwarded to the chain.

    Returns
    -------
    Array or None
        Band-limited float32 filter with a zero DC term, None without a filter.

    Raises
    ------
    TypeError
        If ``chain`` is neither a Compose nor None.
    ValueError
        If the chain produces a tilt stack or has the wrong Fourier-grid shape.
    """
    if chain is not None and not isinstance(chain, Compose):
        raise TypeError(f"Expected a Compose, got {type(chain).__name__}.")
    if chain is None or not len(chain.transforms):
        return None
    if chain.layout != "grid":
        raise ValueError(
            "The filter chain must reconstruct its tilt stack onto a Fourier grid."
        )

    shape = tuple(shape)
    data = jnp.asarray(chain(shape=shape, params=params, real=True, **kwargs)["data"])

    expected = rfft_shape(shape)
    if tuple(data.shape) != expected:
        raise ValueError(
            f"Filter chain evaluated to shape {tuple(data.shape)}, but shape "
            f"{shape} implies a real-input Fourier shape of {expected}."
        )

    return _band_limit(data, shape)


def apply_lowpass(
    data: np.ndarray, resolution: float, spacing: tuple[float, ...] | float
) -> np.ndarray:
    """``data`` lowpass filtered to ``resolution`` in Å, as float32."""
    shape = tuple(int(x) for x in data.shape)
    band = BandPassReconstructed(lowpass=resolution, spacing=spacing)(
        shape=shape, real=True
    )["data"]
    return np.asarray(apply_filter(jnp.asarray(data, jnp.float32), band))
