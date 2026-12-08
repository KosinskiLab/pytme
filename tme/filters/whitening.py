"""
Estimate radial noise spectra for spectral whitening.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import numpy as np

from ..io.tilts import TiltGeometry
from ..utils.tile import tile
from .utils import frequency_magnitude

__all__ = ["whitening_curve"]


def _hann_window(shape: tuple[int, ...]) -> np.ndarray:
    """Separable nD Hann window of the given shape."""
    window = np.ones(shape, dtype=np.float32)
    for axis, length in enumerate(shape):
        w = np.hanning(length + 2)[1:-1].astype(np.float32)
        broadcast = [1] * len(shape)
        broadcast[axis] = length
        window = window * w.reshape(broadcast)
    return window


def _mean_log_periodogram(
    data: np.ndarray,
    patch_size: int,
    overlap: float,
    reject_frac: float,
    max_patches: int,
) -> tuple[np.ndarray, int]:
    """Average the log periodogram over overlapping windowed patches."""
    length = int(patch_size)
    step = max(1, int(length * (1.0 - overlap) + 0.5))
    window = _hann_window((length,) * data.ndim)
    window_power = float((window**2).sum())

    slices = tile(data.shape, (length,) * data.ndim, (step,) * data.ndim, aligned=True)
    if max_patches and len(slices) > max_patches:
        rng = np.random.default_rng(42)
        index = rng.choice(len(slices), int(max_patches), replace=False)

        # Ascending order keeps memory mapped reads walking the file forward.
        slices = [slices[i] for i in np.sort(index)]

    logs, variances = [], []
    for sl in slices:
        patch = np.asarray(data[sl], dtype=np.float32)
        patch = patch - patch.mean()
        rfft = np.fft.rfftn(patch * window)
        psd = (rfft.real**2 + rfft.imag**2) / window_power
        logs.append(np.log(np.fmax(psd, 1e-12)))
        variances.append(float(patch.var()))

    logs = np.asarray(logs)
    variances = np.asarray(variances)
    if logs.shape[0] == 0:
        raise RuntimeError("no usable patches for whitening filter estimation")

    keep = np.ones(logs.shape[0], bool)
    if reject_frac > 0 and logs.shape[0] >= 10:
        keep = variances <= np.quantile(variances, 1.0 - reject_frac)
    if keep.sum() == 0:
        raise RuntimeError("no usable patches after variance rejection")

    return logs[keep].mean(axis=0), int(keep.sum())


def _weighted_log_radial(
    mean_log: np.ndarray,
    weight: np.ndarray,
    shape: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Weighted linear radial average of the log periodogram.

    Returns ``(q, profile)`` with ``q`` the frequency of each shell in cycles per
    sample, 0.5 at Nyquist, and ``profile`` the per shell power, ``nan`` in shells
    that received no weighted samples.
    """
    from scipy import ndimage

    nb = max(shape) // 2 + 1
    freqs = frequency_magnitude(shape=shape, spacing=1.0, real=True)
    shells_per_cycle = 2 * (nb - 1)
    bin_centers = np.arange(nb) / shells_per_cycle
    shells = np.floor(freqs * shells_per_cycle + 0.5).astype(int)

    # Passing index ignores shells beyond Nyquist.
    idx = np.arange(nb)
    wsum = ndimage.sum(weight, labels=shells, index=idx)
    wlog = ndimage.sum(weight * mean_log, labels=shells, index=idx)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = wlog / wsum

    # Debias by Euler-Mascheroni and exponentiate to linear power estimate.
    profile = np.exp(mean + np.euler_gamma)
    profile[wsum == 0] = np.nan
    return bin_centers.astype(np.float32), profile


def _smooth_profile(q: np.ndarray, profile: np.ndarray) -> np.ndarray:
    """Smooth a 1D radial profile in log space and evaluate it at all ``q``."""
    from scipy.interpolate import make_smoothing_spline

    good = np.isfinite(profile) & (profile > 0)
    if good.sum() == 0:
        return profile

    x = q[good].astype(np.float64)
    y = np.log(profile[good]).astype(np.float64)
    grid = q.astype(np.float64)
    if good.sum() < 4:
        filled = np.interp(grid, x, y)
    else:
        filled = make_smoothing_spline(x, y)(grid)
    return np.exp(filled)


def _sampling_weight(
    patch_shape: tuple[int, ...],
    geometry: "TiltGeometry",
) -> np.ndarray:
    """Binary wedge of ``geometry`` on the ``rfftn`` grid of ``patch_shape``."""
    from .wedge import WedgeReconstructed

    wedge = WedgeReconstructed(geometry=geometry, weight_type="binary")
    ret = wedge(shape=patch_shape, real=True)
    return np.asarray(ret["data"], dtype=np.float32)


def whitening_curve(
    data: np.ndarray,
    *,
    geometry: "TiltGeometry | None" = None,
    patch_size: int = 64,
    overlap: float = 0.5,
    reject_frac: float = 0.10,
    max_patches: int = 1024,
) -> np.ndarray:
    """
    Estimate a radial whitening profile from overlapping windowed patches.

    With a ``geometry`` the radial average is restricted to the Fourier region
    the tilts sampled.

    Parameters
    ----------
    data : np.ndarray
        Real space array, may be memory mapped.
    geometry : TiltGeometry, optional
        Acquisition geometry. None applies no wedge weighting.
    patch_size : int, default 64
        Edge length of the hypercubic patch, clamped to the array and rounded
        down to even.
    overlap : float, default 0.5
        Fractional overlap between patches.
    reject_frac : float, default 0.10
        Fraction of the highest variance patches to reject, applied from 10
        patches on.
    max_patches : int, default 1024
        Maximum patch count, drawn at random when exceeded. 0 uses all.

    Returns
    -------
    np.ndarray
        The whitening profile ``1 / sqrt(power)`` with the DC term set to zero and
        normalized to a maximum of one, over equal shells from DC to Nyquist.

    Raises
    ------
    ValueError
        If the effective ``patch_size`` is below 8.
    RuntimeError
        If no patches remain for the estimate.
    """
    patch_size = min(int(patch_size), *data.shape)
    patch_size -= patch_size % 2
    if patch_size < 8:
        raise ValueError(f"patch_size {patch_size} too small to estimate a spectrum")

    mean_log, _ = _mean_log_periodogram(
        data, patch_size, overlap, reject_frac, max_patches
    )

    patch_shape = (int(patch_size),) * data.ndim
    if geometry is None:
        weight = np.ones_like(mean_log)
    else:
        weight = _sampling_weight(patch_shape, geometry)

    q, profile = _weighted_log_radial(mean_log, weight, patch_shape)

    model = _smooth_profile(q, profile)
    w = np.where(model > 0, 1.0 / np.sqrt(model), 0.0)
    w[0] = 0.0
    w = w / max(float(w.max()), 1e-30)
    return w.astype(np.float32)
