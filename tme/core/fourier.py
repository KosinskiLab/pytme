"""
Transform helpers at an explicit transform shape.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import logging
import os
from collections.abc import Callable
from functools import cache, partial
from math import prod

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .geometry import rfft_shape

__all__ = [
    "inverse_scale",
    "irfftn_at",
    "multiplicity",
    "pad_to",
    "phase_ramp",
    "physical",
    "rfftn_at",
    "transform_name",
]

logger = logging.getLogger(__name__)

# Each handler as the name it is registered under and the symbol it is bound from.
_CUDA_INVERSE = ("pytme_unnorm_irfft3d", "UnnormIrfft3dDonate")
_HOST_FORWARD = ("pytme_host_rfft", "HostRfft")
_HOST_INVERSE = ("pytme_host_irfft", "HostIrfftDonate")

# Loaded libraries by path, and the targets registered. Jax takes each once per process.
_loaded: dict[str, object] = {}
_registered: set[str] = set()


def _has_cuda() -> bool:
    """Whether jax is running on a CUDA device."""
    try:
        return any(device.platform in ("cuda", "gpu") for device in jax.devices())
    except Exception:
        return False


def _on_cpu() -> bool:
    try:
        return jax.default_backend() == "cpu"
    except Exception:
        return False


def _library(kind: str) -> str | None:
    try:
        from .._ffi import build as builder
        from .._ffi import build_target, locate
        from ..utils import cache

        if not cache.enabled():
            return None

        found = locate(kind)
        if found is not None:
            return str(found)

        target = build_target(kind)
        target.parent.mkdir(parents=True, exist_ok=True)

        logger.info("Compiling the %s FFT library into %s.", kind, target)
        scratch = target.with_suffix(f".{os.getpid()}.tmp")
        done = builder.build(scratch) if kind == "cuda" else builder.build_host(scratch)
        if done.returncode != 0 or not scratch.exists():
            scratch.unlink(missing_ok=True)
            lines = done.stderr.strip().splitlines()
            logger.warning(
                "The %s FFT library did not compile, using jnp.fft:\n%s",
                kind,
                "\n".join(lines[-8:]) or "the compiler printed nothing",
            )
            return None

        os.replace(scratch, target)
        return str(target)
    except Exception as error:
        logger.warning(
            "The %s FFT library is unavailable, using jnp.fft: %s", kind, error
        )
        return None


@cache
def _cufft_inverse():
    """
    cuFFT's inverse transform, unnormalised, or None where it is unavailable.

    JAX cannot disable the inverse scaling, so this calls cuFFT directly and
    :func:`inverse_scale` applies the ``1/N`` instead. Checked against ``jnp.fft``
    on first use.

    Returns
    -------
    callable or None
        ``(ft, shape) -> Array`` computing the unnormalised inverse.
    """
    path = _library("cuda") if _has_cuda() else None
    if not _load(path, "CUDA", (_CUDA_INVERSE,)):
        return None

    inverse = _donating_inverse(_CUDA_INVERSE[0], rank_attribute=False)
    if not _checked(path, inverse):
        return None
    return _differentiable_inverse(inverse)


def _load(path: str | None, platform: str, targets: tuple) -> bool:
    """Register ``targets`` of the library at ``path`` once per process."""
    if not path or not os.path.exists(path):
        return False
    if path in _loaded:
        return True
    try:
        import ctypes

        lib = ctypes.cdll.LoadLibrary(path)
        for target, symbol in targets:
            capsule = jax.ffi.pycapsule(getattr(lib, symbol))
            if target not in _registered:
                jax.ffi.register_ffi_target(target, capsule, platform=platform)
                _registered.add(target)
    except Exception as error:
        logger.warning("%s did not load, using jnp.fft: %s", path, error)
        return False
    _loaded[path] = lib
    return True


def _donating_inverse(target: str, rank_attribute: bool) -> Callable:
    """The unnormalised inverse FFT handler ``target`` as ``(ft, shape) -> Array``."""

    def inverse(ft: Array, shape: tuple[int, ...]) -> Array:
        # The first result aliases the input, so XLA treats it as consumed and the
        # handler can use it as scratch.
        rank = len(shape)
        call = jax.ffi.ffi_call(
            target,
            (
                jax.ShapeDtypeStruct(ft.shape, jnp.complex64),
                jax.ShapeDtypeStruct((*ft.shape[:-rank], *shape), jnp.float32),
            ),
            vmap_method="broadcast_all",
            input_output_aliases={0: 0},
        )
        _, out = call(ft, rank=np.int32(rank)) if rank_attribute else call(ft)
        return out

    return inverse


def _checked(path: str, inverse: Callable, forward: Callable | None = None) -> bool:
    """Whether the library at ``path`` reproduces ``jnp.fft``, warning if not."""
    if _round_trips(inverse, forward):
        return True
    logger.warning("%s failed its check against jnp.fft, which is used instead.", path)
    return False


def _linear(fn: Callable, reference: Callable) -> Callable:
    """Give an opaque linear map the derivative of ``reference``."""

    @partial(jax.custom_jvp, nondiff_argnums=(1,))
    def apply(x: Array, shape: tuple[int, ...]) -> Array:
        return fn(x, shape)

    @apply.defjvp
    def jvp(
        shape: tuple[int, ...], primals: tuple, tangents: tuple
    ) -> tuple[Array, Array]:
        (x,), (tangent,) = primals, tangents
        return apply(x, shape), reference(tangent, shape)

    return apply


def _differentiable_inverse(inverse: Callable) -> Callable:
    """Give an opaque, unnormalised inverse FFT its exact linear derivative."""
    return _linear(inverse, lambda t, shape: jnp.fft.irfftn(t, s=shape, norm="forward"))


@cache
def _host_transforms():
    """``(rfftn, unnormalised irfftn)`` from the host library, or None off CPU."""
    path = _library("host") if _on_cpu() else None
    if not _load(path, "cpu", (_HOST_FORWARD, _HOST_INVERSE)):
        return None

    def forward(x: Array, shape: tuple[int, ...]) -> Array:
        rank = len(shape)
        out_shape = (*x.shape[:-rank], *rfft_shape(shape))
        return jax.ffi.ffi_call(
            _HOST_FORWARD[0],
            jax.ShapeDtypeStruct(out_shape, jnp.complex64),
            vmap_method="broadcast_all",
        )(x, rank=np.int32(rank))

    inverse = _donating_inverse(_HOST_INVERSE[0], rank_attribute=True)
    if not _checked(path, inverse, forward):
        return None
    return (
        _linear(forward, lambda t, shape: jnp.fft.rfftn(t, s=shape)),
        _differentiable_inverse(inverse),
    )


def transform_name() -> str:
    """Which inverse transforms run through, for the command line report."""
    if _cufft_inverse() is not None:
        return "cuFFT"
    if _host_transforms() is not None:
        return "pocketfft"
    return "jnp.fft"


def _host_applies(shape: tuple[int, ...]) -> bool:
    return len(shape) in (2, 3) and _host_transforms() is not None


def _dft_pad(x: Array, shape: tuple[int, ...]) -> Array:
    """Zero-padded transform as dense DFTs over the padded axes."""
    rank = len(shape)
    out = jnp.fft.rfft(x, n=shape[-1], axis=-1)
    for axis in range(2, rank + 1):
        n_in, n_out = out.shape[-axis], shape[-axis]
        k = jnp.arange(n_out)[:, None]
        j = jnp.arange(n_in)[None, :]
        w = jnp.exp(-2j * jnp.pi * ((k * j) % n_out) / n_out).astype(out.dtype)
        moved = jnp.moveaxis(out, -axis, 0)
        product = jnp.tensordot(w, moved, axes=1, precision=jax.lax.Precision.HIGHEST)
        out = jnp.moveaxis(product, 0, -axis)
    return out


def _round_trips(inverse: Callable, forward: Callable | None = None) -> bool:
    """Whether ``inverse`` (and ``forward``) reproduce ``numpy.fft`` on a small case."""
    try:
        shape = (8,) * 3
        x = np.random.default_rng(0).standard_normal(shape, dtype=np.float32)
        ft = np.fft.rfftn(x).astype(np.complex64)

        # Evaluate eagerly even when first reached while tracing a jitted function.
        # NumPy inputs, so only the handlers compile.
        with jax.ensure_compile_time_eval():
            if forward is not None and not np.allclose(
                forward(jax.device_put(x), shape), ft, atol=1e-3
            ):
                return False
            got = inverse(jax.device_put(ft / np.float32(prod(shape))), shape)
        return bool(np.allclose(got, x, atol=1e-4))
    except Exception:
        return False


def _unnormalised_inverse(shape: tuple[int, ...]) -> Callable | None:
    """The inverse that skips ``1 / N`` at ``shape``, cuFFT for 3D on CUDA, else the host library."""
    inverse = _cufft_inverse()
    if inverse is not None and len(shape) == 3:
        return inverse
    if _host_applies(shape):
        return _host_transforms()[1]
    return None


def inverse_scale(shape: tuple[int, ...]) -> float:
    """
    Scale a spectrum needs for :func:`irfftn_at` to invert :func:`rfftn_at`.

    Parameters
    ----------
    shape : tuple of int
        Transform shape.

    Returns
    -------
    float
        ``1 / prod(shape)`` when an unnormalised inverse will run, otherwise 1.
    """
    return 1.0 if _unnormalised_inverse(shape) is None else 1.0 / prod(shape)


def pad_to(x: Array, shape: tuple[int, ...]) -> Array:
    """
    Zero-pad ``x`` up to ``shape``, keeping the input at the origin.

    Parameters
    ----------
    x : Array
        Input array.
    shape : tuple of int
        Target shape, elementwise not smaller than ``x.shape``.

    Returns
    -------
    Array
        Zero-padded array of shape ``shape``.
    """
    return jnp.pad(x, [(0, a - b) for a, b in zip(shape, x.shape)])


def rfftn_at(x: Array, shape: tuple[int, ...]) -> Array:
    """
    Real-input FFT of ``x`` at ``shape``.

    Parameters
    ----------
    x : Array
        Real input array. Axes beyond the trailing ``len(shape)`` are batch.
    shape : tuple of int
        Transform shape.

    Returns
    -------
    Array
        Fourier coefficients of the half spectrum at ``shape``.
    """
    rank = len(shape)
    if tuple(x.shape[-rank:]) == tuple(shape):
        if x.dtype == jnp.float32 and _host_applies(shape):
            return _host_transforms()[0](x, shape)
        return jnp.fft.rfftn(x, s=shape)

    if _on_cpu():
        return _dft_pad(x, shape)

    out = jnp.fft.rfft(x, n=shape[-1], axis=-1)
    for axis in range(2, rank + 1):
        out = jnp.fft.fft(out, n=shape[-axis], axis=-axis)
    return out


def irfftn_at(ft: Array, shape: tuple[int, ...]) -> Array:
    """
    Inverse of :func:`rfftn_at` at ``shape``.

    Parameters
    ----------
    ft : Array
        Half spectrum at ``shape``, already multiplied by :func:`inverse_scale`.
    shape : tuple of int
        Transform shape.

    Returns
    -------
    Array
        Real array of shape ``shape``.
    """
    # The trailing len(shape) axes are transformed, leading axes are batch.
    inverse = _unnormalised_inverse(shape)
    if inverse is None:
        return jnp.fft.irfftn(ft, s=shape)

    # Correct fallback, but slower due to scaling running after XLA's FFT op.
    if ft.dtype != jnp.complex64:
        return jnp.fft.irfftn(ft, s=shape, norm="forward")
    return inverse(ft, shape)


def phase_ramp(
    shape: tuple[int, ...], delta: Array, index: Array | None = None
) -> Array:
    """
    Half-spectrum phase factor translating an array of ``shape`` by ``delta``.

    Parameters
    ----------
    shape : tuple of int
        Shape of the real input array.
    delta : Array
        Per-axis translation in voxels, shape ``(d,)``. With ``index`` it may
        carry leading axes, ``(..., d)`` giving ``(..., m)``.
    index : Array, optional
        Integer half-grid indices of shape ``(m, d)`` to evaluate at instead of
        the whole half grid.

    Returns
    -------
    Array
        Complex phase factor of shape ``shape[:-1] + (shape[-1] // 2 + 1,)``, or
        ``(..., m)`` at ``index``.
    """
    if index is not None:
        index = jnp.asarray(index)
        delta = jnp.asarray(delta)

        # Unrolled to keep XLA CPU's YNN fusion happy.
        turns = sum(
            index[:, axis] * (delta[..., axis, None] / n)
            for axis, n in enumerate(shape)
        )
        return jnp.exp(-2j * jnp.pi * turns)

    phase = jnp.zeros(rfft_shape(shape))
    for axis, d in enumerate(delta):
        # rfftn halves only the last axis, so it alone uses rfftfreq.
        freq = (
            jnp.fft.rfftfreq(shape[axis])
            if axis == len(shape) - 1
            else jnp.fft.fftfreq(shape[axis])
        )
        view = [1] * len(shape)
        view[axis] = freq.size
        phase = phase - 2.0 * jnp.pi * d * freq.reshape(view)
    return jnp.exp(1j * phase)


def multiplicity(index: Array, shape: tuple[int, ...]) -> Array:
    """
    Hermitian multiplicity of half-grid frequencies.

    Parameters
    ----------
    index : Array
        Integer frequency indices of shape ``(n, d)`` on the rfft half grid
        of ``shape``, with the half axis last.
    shape : tuple of int
        Shape of the real input array.

    Returns
    -------
    Array
        Float32 weights of shape ``(n,)``. A weighted sum over the half grid
        equals the sum over the full grid.
    """
    last = jnp.asarray(index)[:, -1]
    # Only the last axis is halved, so only it has self-mirror planes.
    self_mirror = last == 0
    if shape[-1] % 2 == 0:
        self_mirror = self_mirror | (last == shape[-1] // 2)
    return jnp.where(self_mirror, 1.0, 2.0).astype(jnp.float32)


def physical(index: Array, shape: tuple[int, ...]) -> Array:
    """
    Frequencies in cycles per voxel.

    Parameters
    ----------
    index : Array
        Integer frequency indices of shape ``(n, d)``.
    shape : tuple of int
        Shape of the real input array.

    Returns
    -------
    Array
        Float32 frequencies of shape ``(n, d)``.
    """
    return jnp.asarray(index, dtype=jnp.float32) / jnp.asarray(shape, dtype=jnp.float32)
