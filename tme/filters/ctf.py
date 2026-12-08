"""
Contrast transfer function filters, per tilt and reconstructed.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import ClassVar, Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..io.tilts import TiltGeometry
from .cache import _cached_intermediate
from .compose import ComposableFilter
from .utils import (
    _require_geometry,
    _require_isotropic,
    frequencies,
    frequency_magnitude,
    pad_to_length,
    tilt_plane,
)

__all__ = ["CTF", "CTFReconstructed"]


def _tilt_defoci(
    geometry: "TiltGeometry",
    defocus: tuple[float, ...] | None,
    spacing: float,
    centered_position: tuple[float, float, float] | None = None,
) -> Array:
    """Per-tilt defocus in Å, shifted by the particle offset along each beam."""
    defoci = jnp.asarray(pad_to_length(defocus, geometry.n_tilts))
    if centered_position is None:
        return defoci

    # Sum due to matmul TF32 precision.
    beam_direction = jnp.asarray(geometry.rotations()[:, :, geometry.beam_axis])
    offset = jnp.sum(beam_direction * jnp.asarray(centered_position), axis=-1)
    return defoci + offset * geometry.defocus_sign() * spacing


def _ctf_from_freq2(
    freq2: ArrayLike,
    defocus: ArrayLike,
    wavelength: ArrayLike,
    aberration: ArrayLike,
    phase_shift: ArrayLike,
    amplitude_contrast: ArrayLike,
) -> Array:
    """CTF evaluated at squared spatial frequencies."""
    amplitude_contrast = jnp.asarray(amplitude_contrast)
    chi = defocus - 0.5 * aberration * freq2
    chi = chi * (jnp.pi * wavelength) * freq2
    chi = chi + phase_shift
    chi = chi + jnp.arctan(
        amplitude_contrast / jnp.sqrt(1 - jnp.square(amplitude_contrast))
    )
    return jnp.sin(chi)


@partial(jax.jit, static_argnames=("correction_mode", "with_weights"))
def _ctf_stack(
    freq2: ArrayLike,
    angular: ArrayLike | None,
    noise: ArrayLike | None,
    defocus: ArrayLike,
    delta: ArrayLike | None,
    astigmatism_angle: ArrayLike | None,
    wavelength: ArrayLike,
    spherical_aberration: ArrayLike,
    phase_shift: ArrayLike,
    amplitude_contrast: ArrayLike,
    correction_mode: str,
    with_weights: bool,
) -> tuple[Array, Array | None]:
    """Return the corrected CTF and optionally its uncorrected magnitude."""
    if angular is not None:
        defocus = defocus + delta * jnp.cos(2 * (angular - astigmatism_angle))

    stack = _ctf_from_freq2(
        freq2=freq2,
        defocus=defocus,
        wavelength=wavelength,
        aberration=spherical_aberration * wavelength**2,
        phase_shift=phase_shift,
        amplitude_contrast=amplitude_contrast,
    )

    weights = jnp.abs(stack) if with_weights else None
    if correction_mode == "phase-flip":
        stack = jnp.abs(stack)
    elif correction_mode == "wiener":
        stack = stack / (jnp.square(stack) + noise + 1e-10)
    elif correction_mode != "raw":
        raise ValueError(
            f"Unknown correction_mode '{correction_mode}'. "
            "Use 'raw', 'phase-flip' or 'wiener'."
        )
    return stack, weights


def _wiener_noise(
    shape: tuple[int, ...], spacing: float, falloff: float | None
) -> np.ndarray:
    """``1 / SNR(k)`` with ``SNR(k) = exp(-B k^2 / 4)``, B defaulting to 100 Å^2."""
    freq_grid = frequency_magnitude(shape, spacing=spacing)
    falloff = 100.0 if falloff is None else falloff
    snr = np.exp(-falloff * np.square(freq_grid) / 4.0)
    return np.divide(1.0, snr + 1e-10)


@_cached_intermediate(maxsize=2)
def _box_grid(
    shape: tuple[int, ...], spacing: float, axes: tuple[int, int] = (0, 1)
) -> tuple[np.ndarray, np.ndarray | None]:
    """Squared frequencies over ``shape`` and the angle from ``axes[0]`` toward ``axes[1]``."""
    grids = frequencies(shape, spacing=1)
    freq2 = sum(np.square(x) for x in grids) / spacing**2
    angular = None
    if len(shape) >= 2:
        angular = np.arctan2(grids[axes[1]], grids[axes[0]])
        angular.flags.writeable = False
    freq2.flags.writeable = False
    return freq2, angular


def _astigmatism_axes(
    geometry: TiltGeometry, grid_axes: tuple[int, ...]
) -> tuple[int, int]:
    """Positions in ``grid_axes`` of the sweep and tilt axis, the angle runs between."""
    return grid_axes.index(geometry.sweep_axis), grid_axes.index(geometry.rotation_axis)


class _CTFInputs(NamedTuple):
    """
    Frequency samples and broadcastable CTF terms.

    ``plane`` is the sample shape without the tilt axis. ``parameter`` retrieves
    a CTF field in a shape that broadcasts against ``freq2``.
    """

    freq2: np.ndarray
    angular: "np.ndarray | None"
    plane: tuple[int, ...]
    parameter: Callable[[str], ArrayLike | None]
    defocus: ArrayLike
    wavelength: ArrayLike


@dataclass
class CTF(ComposableFilter):
    """
    Create per-tilt contrast transfer function masks.

    Parameters
    ----------
    defocus : float or tuple of float, optional
        Mean defocus per tilt in Å, positive for underfocus.
    spacing : float or tuple of float, optional
        Spacing in Å per voxel.
    acceleration_voltage : float or tuple of float, optional
        Acceleration voltage in kV.
    spherical_aberration : float or tuple of float, optional
        Spherical aberration in Å.
    amplitude_contrast : float or tuple of float, optional
        Amplitude contrast as a fraction.
    phase_shift : float or tuple of float, optional
        Phase shift in radians.
    astigmatism_angle : float or tuple of float, optional
        Astigmatism angle in radians in the volume frame, from the sweep axis toward
        the tilt axis.
    defocus_delta : float or tuple of float, optional
        Half the difference of the two defocus values in Å.
    correction_mode : {"raw", "wiener", "phase-flip"}, optional
        How the CTF is corrected.
    wiener_falloff : float, optional
        B-factor of the Wiener SNR model in Å², 100 when None.
    geometry : TiltGeometry, optional
        Acquisition geometry.

    Attributes
    ----------
    keeps_weights : bool
        Whether the uncorrected magnitude is returned as reconstruction amplitude.
    """

    defocus: tuple[float, ...] | None = None
    spacing: tuple[float, ...] = 1
    acceleration_voltage: tuple[float, ...] = 300
    spherical_aberration: tuple[float, ...] = 2.7e7
    amplitude_contrast: tuple[float, ...] = 0.07
    phase_shift: tuple[float, ...] = 0
    astigmatism_angle: tuple[float, ...] = 0
    defocus_delta: tuple[float, ...] | None = 0
    correction_mode: Literal["raw", "wiener", "phase-flip"] = "phase-flip"
    wiener_falloff: float | None = None
    geometry: "TiltGeometry | None" = None

    layout = "tilt_stack"
    keeps_weights: ClassVar[bool] = True

    def _prepare_inputs(
        self,
        shape: tuple[int, ...],
        spacing: float,
        centered_position: tuple[float, float, float] | None,
    ) -> _CTFInputs:
        """One plane shared by all tilts, each at its own defocus and wavelength."""
        geometry = _require_geometry(self.geometry, type(self))
        n_tilts = geometry.n_tilts
        plane = tilt_plane(shape, geometry.beam_axis)
        axes = _astigmatism_axes(geometry, tilt_plane(range(3), geometry.beam_axis))
        freq2, angular = _box_grid(tuple(int(x) for x in plane), spacing, axes)

        def per_tilt(value: ArrayLike) -> Array:
            value = jnp.atleast_1d(jnp.asarray(value))
            if value.size not in (1, n_tilts):
                raise ValueError(f"Expected 1 or {n_tilts} values, got {value.size}.")
            return jnp.broadcast_to(value, (n_tilts,)).reshape(
                (n_tilts,) + (1,) * len(plane)
            )

        defocus = _tilt_defoci(geometry, self.defocus, spacing, centered_position)
        voltage = pad_to_length(self.acceleration_voltage, n_tilts) * 1e3
        return _CTFInputs(
            freq2=freq2,
            angular=angular,
            plane=plane,
            parameter=lambda name: per_tilt(getattr(self, name)),
            defocus=per_tilt(defocus),
            wavelength=per_tilt(_compute_electron_wavelength(voltage)),
        )

    def _evaluate(
        self,
        shape: tuple[int, ...],
        centered_position: tuple[float, float, float] | None = None,
        **kwargs: dict,
    ) -> dict:
        """
        Return corrected CTF weights in ``data``.

        ``centered_position`` shifts defocus using the particle offset from the
        volume center in voxels. For a tilt stack, ``data_weights`` holds the
        uncorrected CTF magnitude.
        """
        spacing = _require_isotropic(self.spacing, type(self).__name__)
        inputs = self._prepare_inputs(shape, float(spacing), centered_position)
        parameter = inputs.parameter

        delta = self.defocus_delta
        astigmatic = delta is not None and np.any(np.atleast_1d(np.asarray(delta)) != 0)
        if astigmatic and inputs.angular is None:
            raise ValueError(
                f"Astigmatism needs a plane to be measured in, but shape "
                f"{tuple(shape)} has no second axis."
            )

        noise = None
        if self.correction_mode == "wiener":
            noise = _wiener_noise(inputs.plane, spacing, self.wiener_falloff)

        stack, data_weights = _ctf_stack(
            inputs.freq2,
            inputs.angular if astigmatic else None,
            noise,
            defocus=jnp.asarray(inputs.defocus),
            delta=parameter("defocus_delta") if astigmatic else None,
            astigmatism_angle=parameter("astigmatism_angle") if astigmatic else None,
            wavelength=inputs.wavelength,
            spherical_aberration=parameter("spherical_aberration"),
            phase_shift=parameter("phase_shift"),
            amplitude_contrast=parameter("amplitude_contrast"),
            correction_mode=self.correction_mode,
            with_weights=self.keeps_weights,
        )
        result = {"data": stack, "shape": shape}
        if data_weights is not None:
            result["data_weights"] = data_weights
        return result


def _scalar_parameter(value: ArrayLike | None, name: str) -> ArrayLike | None:
    """Extract one microscope parameter for a continuous CTF mask."""
    if isinstance(value, (tuple, list)) and len(value) == 1:
        value = value[0]

    if np.ndim(value) == 0:
        return value

    if getattr(value, "size", 0) == 1:
        return value.reshape(())

    raise ValueError(f"CTFReconstructed requires a single value for {name}.")


@dataclass
class CTFReconstructed(CTF):
    """
    Create a continuous 3D contrast transfer function mask.

    Microscope parameters take a scalar or a one-element tuple. With geometry,
    ``defocus`` may also supply one value per tilt. The mask uses the mean
    defocus after applying any particle offset. Omitting ``centered_position``
    evaluates at the volume center. Geometry also sets the astigmatism axes.
    """

    layout = "grid"
    keeps_weights: ClassVar[bool] = False

    def _prepare_inputs(
        self,
        shape: tuple[int, ...],
        spacing: float,
        centered_position: tuple[float, float, float] | None,
    ) -> _CTFInputs:
        """Prepare the frequency grid and a single value per microscope parameter."""
        parameters = {
            name: _scalar_parameter(getattr(self, name), name)
            for name in (
                "acceleration_voltage",
                "spherical_aberration",
                "amplitude_contrast",
                "phase_shift",
                "astigmatism_angle",
                "defocus_delta",
            )
        }
        if self.geometry is not None and (
            centered_position is not None or np.size(self.defocus) != 1
        ):
            defocus = _tilt_defoci(
                self.geometry, self.defocus, spacing, centered_position
            ).mean()
        else:
            defocus = _scalar_parameter(self.defocus, "defocus")

        shape = tuple(int(x) for x in shape)
        axes = (0, 1)
        if self.geometry is not None:
            grid = (
                range(3)
                if len(shape) == 3
                else tilt_plane(range(3), self.geometry.beam_axis)
            )
            axes = _astigmatism_axes(self.geometry, tuple(grid))
        freq2, angular = _box_grid(shape, spacing, axes)
        voltage = parameters["acceleration_voltage"] * 1e3

        return _CTFInputs(
            freq2=freq2,
            angular=angular,
            plane=shape,
            parameter=parameters.__getitem__,
            defocus=defocus,
            wavelength=_compute_electron_wavelength(voltage),
        )


def _compute_electron_wavelength(v: float = 300e3) -> float:
    """Relativistic electron wavelength in Å for a voltage in V."""
    return 12.2643247 / np.sqrt(v * (1 + v * 0.978466e-6))
