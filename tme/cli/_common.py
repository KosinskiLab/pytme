"""
Validators, output formatting and log configuration for the CLI.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import argparse
import logging
import os
import random
import re
import sys
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cache
from importlib.resources import files
from os.path import abspath, dirname, exists
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from .. import version

if TYPE_CHECKING:
    from ..io import Density, Frame, PoseTable
    from ..io.tilts import TiltSeries

__all__ = [
    "AliasedAction",
    "DeviceSpec",
    "RenamedAction",
    "add_filter_arguments",
    "check_bounded_dtype",
    "check_devices",
    "check_positive",
    "check_symmetry",
    "ensure_directory",
    "existing_file",
    "file_stem",
    "format_flag",
    "format_quantity",
    "geometry_from_wedge_axes",
    "is_score_volume",
    "load_mask",
    "load_target_template",
    "load_template",
    "load_tilt_series",
    "mask_states",
    "print_block",
    "print_density",
    "print_entry",
    "print_filters",
    "read_mapped",
    "sanitize_name",
    "setup_devices",
    "setup_filter",
    "setup_jax_cache",
    "setup_logging",
    "version",
]


class _LevelFormatter(logging.Formatter):
    """Plain text at INFO, tagged elsewhere."""

    def format(self, record: logging.LogRecord):
        if record.levelno == logging.INFO:
            return record.getMessage()
        message = record.getMessage()
        if record.name == "py.warnings":
            # captureWarnings includes the file, category and source line.
            # Those belong to Python's warning display, not the CLI log format.
            message = re.sub(r"^.*?:\d+: [\w.]+: ", "", message.splitlines()[0])
        return f"[{record.levelname}] {message}"


def setup_jax_cache() -> str | None:
    """
    Configure JAX's persistent cache before its first computation.

    Returns
    -------
    str or None
        Directory in use, or None where caching was declined.
    """
    import jax

    from ..utils import cache

    if not cache.enabled():
        return None

    # XLA's autotune cache writes temporary files that fail on some network
    # filesystems, so the extra XLA caches are opt-in.
    if "JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES" not in os.environ:
        jax.config.update("jax_persistent_cache_enable_xla_caches", "none")

    # Filters compile many small programs, which are worth caching.
    if "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS" not in os.environ:
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)

    if os.environ.get("JAX_COMPILATION_CACHE_DIR"):
        return os.environ["JAX_COMPILATION_CACHE_DIR"]

    path = cache.subdir("jax")
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError:
        # A read-only or full home is not a reason to fail a run.
        return None
    jax.config.update("jax_compilation_cache_dir", str(path))
    return str(path)


def setup_logging(level: int = logging.INFO) -> None:
    """Attach one stderr handler to ``tme`` and route Python warnings through it."""
    marker = "_pytme_cli_handler"

    logger = logging.getLogger("tme")
    logger.setLevel(level)
    handler = next((h for h in logger.handlers if getattr(h, marker, False)), None)
    if handler is None:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(_LevelFormatter())
        setattr(handler, marker, True)
        logger.addHandler(handler)

    logging.captureWarnings(True)
    warning_logger = logging.getLogger("py.warnings")
    warning_logger.setLevel(level)
    if handler not in warning_logger.handlers:
        warning_logger.addHandler(handler)


def file_stem(filename: str) -> str:
    """Basename of a file without its extension, gzip suffix included."""
    from ..io._files import strip_gz

    return Path(strip_gz(Path(filename).name)).stem


def is_score_volume(data: Any) -> bool:
    """
    Whether a stored matching result holds a score volume and its rotation table.

    Parameters
    ----------
    data : Any
        Root value of a ``pytme match`` result, as :func:`deserialize` returns it.
    """
    FIELD = ("scores", "rotation_index", "rotations", "metadata", "mean_square")

    fields = getattr(data, "_fields", ())
    if not all(name in fields for name in FIELD):
        return False

    # Only shapes are read, so the guard loads no data.
    if getattr(data.scores, "ndim", 0) < 2:
        return False
    if getattr(data.rotation_index, "shape", None) != data.scores.shape:
        return False

    rotations = data.rotations
    if getattr(rotations, "ndim", 0) != 3:
        return False
    if not np.issubdtype(rotations.dtype, np.number):
        return False
    return rotations.shape[-1] == rotations.shape[-2]


class MatchMetadata(NamedTuple):
    """Metadata of a match result, with the command arguments as provenance."""

    target_origin: np.ndarray
    spacing: np.ndarray
    target_path: str
    template_path: str | None
    template_mask_path: str | None
    source_shape: tuple[int, ...]
    source_spacing: tuple[float, ...]
    crop_ratio: tuple[int, int]
    schema_version: int = 1
    arguments: Any = None

    @classmethod
    def from_result(cls, metadata: Any) -> "MatchMetadata":
        """Read the current match metadata schema."""
        try:
            version = metadata.schema_version
            if version != 1:
                raise ValueError(f"Unsupported match metadata version {version!r}.")
            return cls(**{name: getattr(metadata, name) for name in cls._fields})
        except AttributeError as error:
            raise ValueError(f"Match metadata is missing {error.name!r}.") from error


def sanitize_name(name: str) -> str:
    return name.title().replace("_", " ").replace("-", " ")


def print_entry(logger: logging.Logger) -> None:
    """Print the pytme version under a random banner from ``banners.txt``."""
    text = files("tme.cli").joinpath("banners.txt").read_text(encoding="utf-8")
    banners = [x.strip("\n") for x in re.split(r"^%$", text, flags=re.M) if x.strip()]
    release = version()
    label = "(version unknown)" if release == "unknown" else f"({release})"
    logger.info("\n" + random.choice(banners).replace("{version}", label) + "\n")


def print_block(
    name: str, data: dict, logger: logging.Logger, *, label_width: int = 28
) -> None:
    lines = [f"\n> {name}"]
    for key, value in data.items():
        if isinstance(value, (bool, np.bool_)):
            value = format_flag(value)
        elif isinstance(value, np.ndarray):
            value = value.shape
        lines.append(f"  - {str(key) + ':':<{label_width}} {str(value)}")
    logger.info("\n".join(lines))


def _format_spacing(arr: tuple[float, ...] | np.ndarray, decimals: int = 2):
    return tuple(round(float(x), decimals) for x in np.atleast_1d(arr))


def format_flag(value: bool | np.bool_) -> str:
    """Display a boolean option consistently across CLI blocks."""
    return "enabled" if value else "disabled"


def format_quantity(value: Any, unit: str, *, collapse_equal: bool = False) -> str:
    """Format axis values and their unit, optionally collapsing equal values."""
    values = np.asarray(value).ravel()
    if (
        collapse_equal
        and values.size > 1
        and np.allclose(values, values[0], rtol=1e-6, atol=0)
    ):
        values = values[:1]
    formatted = ", ".join(f"{float(x):.5g}" for x in values)
    return f"{formatted} ({unit})"


def _available_memory(devices: Sequence[Any]) -> int:
    """Allocator capacity in bytes, counting host RAM once for all CPU devices."""
    total, host = 0, 0
    for device in devices:
        stats = None
        try:
            stats = device.memory_stats()
        except Exception:
            stats = None

        # CPU device do not report their limits so we use the host's memory.
        limit = None
        if stats:
            limit = stats.get("bytes_limit") or stats.get("bytes_reservable_limit")
        if limit:
            total += int(limit)
        else:
            host += 1
            if getattr(device, "platform", "cpu") != "cpu":
                warnings.warn(
                    f"{device.platform} devices report no memory limit, planning "
                    "against host memory. Set --memory-scaling if that is wrong."
                )

    if host:
        from ..runtime.memory import host_memory

        physical = host_memory()

        if physical is None:
            physical = 32 << 30
            warnings.warn(
                f"Could not read host memory, planning against "
                f"{physical >> 30} GiB. Set --memory-scaling if that is wrong."
            )
        total += int(physical)
    return int(total)


def geometry_from_wedge_axes(
    wedge_axes: tuple[int, int], angles: Sequence[float] | np.ndarray
) -> Any:
    """
    Build the acquisition geometry ``--wedge-axes`` describes.

    Parameters
    ----------
    wedge_axes : tuple of int
        ``(beam, sweep)``. ``sweep`` is perpendicular to the beam and the rotation
        axis. The rotation axis is the remaining one.
    angles : sequence of float
        Tilt angles in degrees.

    Returns
    -------
    :py:class:`tme.io.tilts.TiltGeometry`

    Raises
    ------
    ValueError
        If ``beam`` and ``sweep`` are equal or not valid axes.
    """
    from ..io.tilts import AXES, TiltGeometry

    beam, sweep = (int(x) for x in wedge_axes)
    if beam == sweep or not {beam, sweep} <= set(AXES.values()):
        raise ValueError(
            f"--wedge-axes {beam},{sweep} must name two distinct axes "
            f"in {sorted(AXES.values())}."
        )

    rot_axis = min(i for i in range(3) if i not in (sweep, beam))
    names = {v: k for k, v in AXES.items()}
    return TiltGeometry(angles, tilt_axis=names[rot_axis], beam=names[beam])


def load_tilt_series(paths: Sequence[str] | None):
    """Merge every ``--tilt-file`` into one TiltSeries, or None if there are none."""
    from ..io.tilts import TiltSeries

    series = None
    for path in paths or ():
        current = TiltSeries.from_file(path)
        series = current if series is None else series.merge(current)
    return None if series is None else series.used()


def has_per_tilt_ctf(
    args: argparse.Namespace, tilt_series: "TiltSeries | None"
) -> bool:
    """Whether :func:`setup_filter` adds a per-tilt :class:`~tme.filters.ctf.CTF`."""
    return (
        tilt_series is not None
        and tilt_series.defocus is not None
        and args.ctf_correction != "none"
    )


def print_filters(
    args: argparse.Namespace, tilt_series: "TiltSeries | None", logger: logging.Logger
):
    """Log the filters ``setup_filter`` builds from ``args``."""
    filter_args = {
        "Lowpass": format_quantity(args.lowpass, "Å")
        if args.lowpass is not None
        else None,
        "Highpass": format_quantity(args.highpass, "Å")
        if args.highpass is not None
        else None,
        "Spectral Whitening": args.whiten_spectrum or None,
        "Laplace": args.laplace or None,
        "Wedge Axes": (
            f"Beam: {'XYZ'[args.wedge_axes[0]]}; Sweep: {'XYZ'[args.wedge_axes[1]]}"
            if args.tilt_file
            else None
        ),
        "Tilt Files": ", ".join(args.tilt_file) if args.tilt_file else None,
        "Tilt Weighting": args.tilt_weighting if args.tilt_file else None,
    }
    if args.defocus is not None:
        filter_args["Defocus"] = format_quantity(args.defocus, "Å")
    has_file_ctf = tilt_series is not None and tilt_series.defocus is not None
    if has_file_ctf or args.defocus is not None:
        filter_args["CTF Correction"] = args.ctf_correction
    filter_args = {k: v for k, v in filter_args.items() if v is not None}
    if len(filter_args):
        print_block(name="Filters", data=filter_args, logger=logger)


def setup_filter(
    args: argparse.Namespace,
    tilt_series: "TiltSeries | None",
    template_shape: tuple[int, ...],
    spacing: tuple[float, ...],
    target: np.ndarray,
):
    """Compose the template and target filter chains."""
    from .. import filters

    template_filter, target_filter = [], []

    if tilt_series is None and args.tilt_weighting not in (None, "binary"):
        warnings.warn(
            f"--tilt-weighting {args.tilt_weighting} is ignored without --tilt-file."
        )

    geometry = None
    if tilt_series is not None and tilt_series.geometry is not None:
        # The wedge spans the tilt range, which one angle leaves without width.
        if np.unique(tilt_series.geometry.tilt_angles()).size < 2:
            raise ValueError("--tilt-file needs at least two distinct tilt angles.")
        geometry = geometry_from_wedge_axes(
            args.wedge_axes, tilt_series.geometry.tilt_angles()
        )
        geometry = replace(
            geometry,
            level_x=tilt_series.geometry.level_x,
            level_y=tilt_series.geometry.level_y,
            defocus_handedness=tilt_series.geometry.defocus_handedness,
        )

    wedge = None
    if tilt_series is not None:
        if tilt_series.geometry is None:
            tilt_series.require_complete()

        exposure = tilt_series.exposure
        if args.tilt_weighting == "grigorieff" and exposure is not None:
            # The kernel's critical exposure is for 300 kV, cisTEM scales it by voltage.
            voltage = args.acceleration_voltage or tilt_series.acceleration_voltage
            factor = np.interp(voltage or 300.0, (100, 200, 300), (0.532, 0.8, 1.0))
            exposure = np.divide(exposure, factor)

        # Both weight by angle alone, so the wedge is reconstructed once.
        kind = filters.Wedge
        if args.tilt_weighting in ("angle", "binary"):
            kind = filters.WedgeReconstructed
        wedge = kind(
            weights=exposure,
            geometry=geometry,
            weight_type=args.tilt_weighting,
            spacing=spacing,
        )
        template_filter.append(wedge)

        wedge_target = filters.WedgeReconstructed(
            weight_type="binary",
            create_continuous_wedge=True,
            geometry=geometry,
            spacing=spacing,
        )
        target_filter.append(wedge_target)

    per_tilt_ctf = has_per_tilt_ctf(args, tilt_series)
    reconstructed_ctf = args.defocus is not None and args.ctf_correction != "none"
    if per_tilt_ctf or reconstructed_ctf:
        ctf_kw = {
            "spherical_aberration": _mm_to_angstrom(args.spherical_aberration),
            "acceleration_voltage": args.acceleration_voltage,
            "amplitude_contrast": args.amplitude_contrast,
            "phase_shift": args.phase_shift,
        }
        ctf_kw = {k: v for k, v in ctf_kw.items() if v is not None}

        if "phase_shift" in ctf_kw:
            ctf_kw["phase_shift"] = np.radians(ctf_kw["phase_shift"])

        if per_tilt_ctf:
            ctf_fields = tilt_series.ctf_parameters()

            # Explicit CLI flags supersede whatever the ctf file carried.
            ctf_fields.update(ctf_kw)

            ctf = filters.CTF(geometry=geometry, **ctf_fields)
        else:
            ctf = filters.CTFReconstructed(defocus=args.defocus, **ctf_kw)

        ctf.correction_mode = args.ctf_correction
        ctf.spacing = spacing
        template_filter.append(ctf)

    if args.lowpass is not None or args.highpass is not None:
        if args.lowpass is not None and args.highpass is not None:  # noqa: SIM102
            if args.lowpass >= args.highpass:
                raise ValueError("--lowpass should be smaller than --highpass.")

        bandpass = filters.BandPassReconstructed(
            lowpass=args.lowpass,
            highpass=args.highpass,
            spacing=spacing,
        )
        template_filter.append(bandpass)
        target_filter.append(bandpass)

    if args.laplace:
        template_filter.append(filters.Laplace())
        target_filter.append(filters.Laplace())

    tilt_count = sum(f.layout == "tilt_stack" for f in template_filter)
    template_filter = sorted(
        template_filter, key=lambda f: f.layout == "tilt_stack", reverse=True
    )
    if tilt_count:
        weighting = getattr(args, "reconstruction_weighting", None)
        reconstruction = filters.ReconstructFromTilt(
            geometry=geometry,
            **({} if weighting is None else {"reconstruction_weighting": weighting}),
        )
        template_filter.insert(tilt_count, reconstruction)

    if args.whiten_spectrum:
        patch_size = max(64, 1 << (max(template_shape) - 1).bit_length())
        patch_size = min(patch_size, 256, min(target.shape))
        max_patches = int(np.clip(round(1024 * 64**3 / patch_size**3), 64, 1024))

        profile = filters.whitening_curve(
            data=np.asarray(target),
            geometry=geometry,
            patch_size=patch_size,
            max_patches=max_patches,
        )
        whitening_filter = filters.Curve(spectrum=profile)
        template_filter.append(whitening_filter)
        target_filter.append(whitening_filter)

    template_filter = filters.Compose(template_filter) if len(template_filter) else None
    target_filter = filters.Compose(target_filter) if len(target_filter) else None

    return template_filter, target_filter


def _add_tilt_file_argument(
    filter_group: argparse._ArgumentGroup, aliases: bool = True
) -> None:
    """Add ``--tilt-file`` and its deprecated aliases."""
    names = ["--tilt-file"]
    if aliases:
        names += ["--tilt-angles", "--ctf-file"]

    filter_group.add_argument(
        *names,
        dest="tilt_file",
        nargs="+",
        default=[],
        metavar="FILE",
        type=existing_file,
        action=AliasedAction,
        help="Tilt series metadata from Warp/M, RELION, STOPGAP, IMOD, AreTomo3, "
        "CTFFIND or a '# fields:' table, see the conventions guide. Several files may "
        "describe one series. Example: --tilt-file ts.tlt ts_CTF.txt.",
    )


def _add_filter_arguments(filter_group: argparse._ArgumentGroup) -> None:
    """Add ``--lowpass`` through ``--tilt-weighting``."""
    filter_group.add_argument(
        "--lowpass",
        type=check_positive,
        help="Lowpass resolution (Å) for template and target.",
    )
    filter_group.add_argument(
        "--highpass",
        type=check_positive,
        help="Highpass resolution (Å) for template and target.",
    )
    filter_group.add_argument(
        "--whiten-spectrum",
        action="store_true",
        help="Whiten template and target using the target's radial spectrum.",
    )
    filter_group.add_argument(
        "--laplace",
        action="store_true",
        help="Discrete Laplacian filter for template and target.",
    )
    filter_group.add_argument(
        "--reconstruction-weighting",
        type=str,
        default=None,
        choices=["uniform", "amplitude"],
        help="Tilt overlap weighting used for reconstruction: amplitude (Warp) or "
        "uniform (AreTomo3, IMOD).",
    )
    filter_group.add_argument(
        "--wedge-axes",
        type=check_wedge_axes,
        default="2,0",
        help="Beam axis, then the axis it tilts toward (e.g. 2,0). "
        "The remaining axis is the tilt axis.",
    )
    filter_group.add_argument(
        "--tilt-weighting",
        type=str,
        choices=["binary", "angle", "relion", "grigorieff"],
        default="binary",
        help="binary weights tilts equally; angle uses the cosine of the tilt angle. "
        "relion/grigorieff also weight by the exposure stated in --tilt-file.",
    )


def _add_ctf_arguments(ctf_group: argparse._ArgumentGroup) -> None:
    """Add ``--defocus`` through ``--ctf-correction``."""
    ctf_group.add_argument(
        "--defocus", type=float, help="Defocus in Å when --tilt-file states none."
    )
    ctf_group.add_argument(
        "--phase-shift",
        type=float,
        help="Phase shift in degrees, overrides --tilt-file (default: 0).",
    )
    ctf_group.add_argument(
        "--acceleration-voltage",
        type=check_bounded_dtype(float, 0.0),
        help="Acceleration voltage in kV, overrides --tilt-file (default: 300).",
    )
    ctf_group.add_argument(
        "--spherical-aberration",
        type=check_bounded_dtype(float, 0.0),
        help="Spherical aberration in mm, overrides --tilt-file (default: 2.7).",
    )
    ctf_group.add_argument(
        "--amplitude-contrast",
        type=check_bounded_dtype(float, 0.0),
        help="Amplitude contrast, overrides --tilt-file (default: 0.07).",
    )
    ctf_group.add_argument(
        "--ctf-correction",
        type=str,
        default="phase-flip",
        choices=["phase-flip", "raw", "none"],
        help="Target CTF correction; none ignores CTF metadata from --tilt-file.",
    )


def add_filter_arguments(
    parser: argparse.ArgumentParser,
) -> tuple[argparse._ArgumentGroup, argparse._ArgumentGroup]:
    """Add the "Filters" and "Contrast Transfer Function" argument groups."""
    filter_group = parser.add_argument_group("Filters")
    ctf_group = parser.add_argument_group("Contrast Transfer Function")

    _add_tilt_file_argument(filter_group, aliases=False)
    _add_filter_arguments(filter_group)
    _add_ctf_arguments(ctf_group)

    return filter_group, ctf_group


def check_positive(value: str):
    ivalue = float(value)
    if not np.isfinite(ivalue) or ivalue <= 0:
        raise argparse.ArgumentTypeError(f"{value} is an invalid positive float.")
    return ivalue


def check_wedge_axes(value: str) -> tuple[int, int]:
    """Two distinct axes out of 0, 1 and 2, the beam and its sweep."""
    try:
        axes = tuple(int(x) for x in value.split(","))
    except ValueError:
        axes = ()
    if len(axes) != 2 or len(set(axes)) != 2 or not set(axes) <= {0, 1, 2}:
        raise argparse.ArgumentTypeError(
            f"{value} is not two distinct axes out of 0, 1 and 2."
        )
    return axes


def check_score(name: str) -> str:
    """A score name, refusing the ones dropped in version 1.0."""
    if name == "NCC":
        raise argparse.ArgumentTypeError(
            "NCC was DROPPED in version 1.0, use FLCSphericalMask"
        )
    return name


def check_bounded_dtype(
    dtype: type, min_val: float | None = None, max_val: float | None = None
):
    min_val = dtype(min_val) if min_val is not None else min_val
    max_val = dtype(max_val) if max_val is not None else max_val

    def validator(value: str):
        fvalue = dtype(value)
        if not np.isfinite(fvalue):
            raise argparse.ArgumentTypeError(f"Value must be finite, got {fvalue}")

        if min_val is not None and max_val is not None:
            if not min_val <= fvalue <= max_val:
                raise argparse.ArgumentTypeError(
                    f"Value must be between {min_val} and {max_val}, got {fvalue}"
                )
        elif min_val is not None and fvalue < min_val:
            raise argparse.ArgumentTypeError(
                f"Value must be >= {min_val}, got {fvalue}"
            )
        elif max_val is not None and fvalue > max_val:
            raise argparse.ArgumentTypeError(
                f"Value must be <= {max_val}, got {fvalue}"
            )

        return fvalue

    return validator


@dataclass(frozen=True)
class DeviceSpec:
    """Devices requested with ``-n``."""

    platform: str | None = None
    count: int | None = None
    indices: tuple[int, ...] | None = None

    def __str__(self) -> str:
        """The spec in ``-n`` syntax, parseable by :func:`check_devices`."""
        if self.indices is not None:
            return f"gpu-indices:{','.join(str(i) for i in self.indices)}"
        if self.platform and self.count:
            return f"{self.platform}:{self.count}"
        if self.platform:
            return self.platform
        return "auto"

    @cache
    def export(self) -> None:
        """
        Restrict ``CUDA_VISIBLE_DEVICES`` to ``indices``, or to the first ``count``
        cards for ``gpu:<count>``.

        Indices are relative to the cards already visible, so with
        ``CUDA_VISIBLE_DEVICES=4,5,6,7``, ``gpu-indices:1`` selects card 5. Call
        before jax initialises a backend. Each spec is exported only once per
        process so repeated startup does not reindex the restricted selection.

        Raises
        ------
        ValueError
            If an index exceeds the number of visible cards.
        """
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        entries = [x.strip() for x in visible.split(",") if x.strip()]
        if self.indices is None:
            if self.platform != "gpu" or self.count is None:
                return

            # An empty value hides every card on purpose.
            if "CUDA_VISIBLE_DEVICES" in os.environ and not entries:
                return
            # CUDA reserves memory on every card it can see, used or not.
            keep = entries or [str(i) for i in range(self.count)]
            os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(keep[: self.count])
            return

        if not entries:
            os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in self.indices)
            return

        if max(self.indices) >= len(entries):
            raise ValueError(
                f"gpu-indices asks for card {max(self.indices)}, but only "
                f"{len(entries)} are visible (CUDA_VISIBLE_DEVICES={visible}). "
                "Indices count within the visible cards."
            )
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(entries[i] for i in self.indices)


# The forms ``-n`` accepts.
DEVICE_FORMS = (
    "auto",
    "cpu",
    "cpu:<count>",
    "gpu",
    "gpu:<count>",
    "gpu-indices:<i,j,k>",
)


def check_devices(value: str) -> DeviceSpec:
    """Parse ``-n`` into a :class:`DeviceSpec`, see :data:`DEVICE_FORMS`."""

    def fail(reason: str):
        forms = ", ".join(DEVICE_FORMS)
        return argparse.ArgumentTypeError(f"{reason} Expected one of {forms}.")

    text = value.strip().lower()
    if text == "auto":
        return DeviceSpec()

    head, _, tail = text.partition(":")
    if not _:
        if head in ("cpu", "gpu"):
            return DeviceSpec(platform=head)
        raise fail(f"Cannot read {value!r} as a device specification.")

    if head == "gpu-indices":
        try:
            indices = tuple(int(x) for x in tail.split(","))
        except ValueError:
            raise fail(f"{tail!r} is not a comma-separated list of card indices.")
        if not len(indices) or min(indices) < 0:
            raise fail(f"{tail!r} is not a comma-separated list of card indices.")
        if len(set(indices)) != len(indices):
            raise fail(f"{tail!r} names the same card twice.")
        return DeviceSpec(platform="gpu", indices=indices)

    if head not in ("cpu", "gpu"):
        raise fail(f"{head!r} is not a platform.")
    if not tail.isdigit() or int(tail) < 1:
        raise fail(f"{tail!r} is not a device count.")
    return DeviceSpec(platform=head, count=int(tail))


def _pin_cores(count: int | None) -> int:
    """
    Restrict this process to ``count`` of the cores it may run on.

    Parameters
    ----------
    count : int, optional
        Cores to keep, every core the process may run on if None.

    Returns
    -------
    int
        The number of cores kept.

    Raises
    ------
    ValueError
        If ``count`` exceeds the cores the process may run on.
    """
    try:
        allowed = sorted(os.sched_getaffinity(0))
    except AttributeError:
        # macOS has no affinity, so the count only sizes the devices.
        allowed = list(range(os.cpu_count() or 1))

    if count is None:
        return len(allowed)
    if count > len(allowed):
        raise ValueError(
            f"Asked for {count} cores, this process may run on {len(allowed)}."
        )
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, allowed[:count])
    return count


def _setup_cpu(count: int | None) -> None:
    import jax

    cores = _pin_cores(count)
    if "JAX_NUM_CPU_DEVICES" not in os.environ:
        # Useful split for tomograms. Might not be ideal for everything.
        jax.config.update("jax_num_cpu_devices", max(1, cores // 8))


def add_device_arguments(group: argparse._ArgumentGroup) -> None:
    """Add --devices and --memory-scaling, shared by match and refine."""
    group.add_argument(
        "-n",
        "--devices",
        type=check_devices,
        default="auto",
        metavar="SPEC",
        help="Devices to run on. 'auto' uses every visible GPU, or every core the "
        "process may run on if there is none. Also takes GPUs ('gpu:4'), cores "
        "('cpu:16') or specific cards ('gpu-indices:0,2').",
    )
    group.add_argument(
        "--memory-scaling",
        type=check_bounded_dtype(float, 0.0, 1.0),
        default=0.85,
        help="Usable fraction of the GPU memory pool or host RAM (CPU).",
    )


def start_devices(args: argparse.Namespace, logger: logging.Logger) -> tuple:
    """Devices of ``args.devices`` and the compilation cache directory, or None."""
    # The spec sets environment variables that jax reads on import.
    args.devices.export()

    os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.9")
    print_entry(logger)
    return setup_devices(args.devices), setup_jax_cache()


def memory_budget(devices: Sequence[Any], scaling: float) -> tuple[int, int]:
    """Bytes a run may use per device, and the bytes each device holds."""
    available = _available_memory(devices)
    return int(scaling * available) // len(devices), available // len(devices)


def computation_block(
    devices: Sequence[Any],
    budget: int,
    available: int,
    cache_dir: str | None,
    **entries: Any,
) -> dict:
    """The Computation block both match and refine print, with their own ``entries``."""
    from ..core import fourier

    return {
        "Devices": ", ".join(str(d) for d in devices),
        "Memory": f"{budget // 1000000} of {available // 1000000} MB per device",
        **entries,
        "FFT": fourier.transform_name(),
        "Compilation Cache": cache_dir or "off",
    }


def setup_devices(spec: DeviceSpec) -> tuple:
    """
    Configure and resolve the devices in ``spec``.

    Parameters
    ----------
    spec : DeviceSpec

    Returns
    -------
    tuple of jax.Device

    Raises
    ------
    ValueError
        If a platform has fewer devices than requested, or the number of GPUs
        found differs from the number of card indices.
    """
    import jax

    from ..runtime.shard import resolve_devices

    if spec.platform == "cpu":
        _setup_cpu(spec.count)
        if "JAX_PLATFORMS" not in os.environ:
            jax.config.update("jax_platforms", "cpu")
    elif spec.platform is None:
        try:
            _setup_cpu(None)
        except RuntimeError:
            pass

    if spec.indices is not None:
        found = resolve_devices("gpu")
        if len(found) != len(spec.indices):
            raise ValueError(
                f"Asked for cards {list(spec.indices)}, found {len(found)}. CUDA "
                "reports no devices if an index does not exist."
            )
        return found

    if spec.platform is None:
        return resolve_devices(True)

    found = resolve_devices(spec.platform)
    if spec.count is None or spec.platform == "cpu":
        return found
    if spec.count > len(found):
        raise ValueError(
            f"Asked for {spec.count} {spec.platform} devices, {len(found)} are "
            "addressable."
        )
    return found[: spec.count]


def fit_devices(
    devices: Sequence[Any], max_workers: int, logger: logging.Logger
) -> Sequence[Any]:
    """The first ``max_workers`` devices, warning when some stay idle."""
    if len(devices) <= max_workers:
        return devices

    logger.warning(
        f"Using {max_workers} of {len(devices)} devices, the plan has no work for "
        "the others."
    )
    return devices[:max_workers]


def check_symmetry(value: str) -> str:
    """Validate a C<n>, D<n>, T, O or I symmetry and return it upper case."""
    if not re.fullmatch(r"(?:[CDcd][1-9][0-9]*|[IOTiot])", value or ""):
        raise argparse.ArgumentTypeError(
            f"Invalid symmetry '{value}'. Use C<n>, D<n>, T, O, or I."
        )
    return value.upper()


def existing_file(path: str) -> str:
    if not exists(path):
        raise argparse.ArgumentTypeError(f"File not found: {path}")
    return abspath(path)


def ensure_directory(path: str) -> str:
    """Create the parent directory of ``path`` and return ``path``."""
    if directory := dirname(str(path)):
        os.makedirs(directory, exist_ok=True)
    return path


def read_mapped(path: str) -> "Density":
    """Read ``path``, memory mapped unless it is gzip compressed."""
    from ..io import Density
    from ..io._files import is_gzipped

    return Density.from_file(path, use_memmap=not is_gzipped(path))


def load_mask(
    density: "Density", mask_path: str | None, mapped: bool = False
) -> np.ndarray | None:
    """
    Read a mask and check it against ``density``, warning on a spacing mismatch.

    Parameters
    ----------
    density : Density
        Density the mask belongs to.
    mask_path : str, optional
        Path to the mask, ``None`` for no mask.
    mapped : bool, optional
        Memory map the mask where possible, see :py:func:`read_mapped`.

    Returns
    -------
    np.ndarray or None
        The mask array, None if ``mask_path`` is None.

    Raises
    ------
    ValueError
        If the mask does not share the density's shape.
    """
    from ..io import Density

    if mask_path is None:
        return None

    mask = read_mapped(mask_path) if mapped else Density.from_file(mask_path)

    if not np.allclose(mask.shape, density.shape):
        raise ValueError(
            f"{mask_path} has shape {mask.shape}, expected {density.shape}."
        )

    if not np.allclose(mask.spacing, density.spacing, atol=0.01):
        warnings.warn(
            f"{mask_path} has spacing {mask.spacing}, expected {density.spacing}."
        )

    return mask.data


def load_template(filename: str, spacing: Any) -> tuple[Any, Any]:
    """
    Read a template from a density or an atomic model.

    Parameters
    ----------
    filename : str
        Path to a density or a structure file.
    spacing : tuple of float
        Spacing to discretize a structure on, ignored for a density.

    Returns
    -------
    tuple of Density and Structure
        The structure is ``None`` if the file is a density.
    """
    from ..io import Density, Structure, is_structure_file

    if not is_structure_file(filename):
        return Density.from_file(filename), None

    structure = Structure.from_file(filename)
    return structure.to_density(spacing=spacing, center=True), structure


def load_target_template(
    target_path: str,
    template_path: str,
    spacing: float | None = None,
) -> tuple:
    """Load the target and template, optionally overriding the target spacing."""
    target = read_mapped(target_path)
    if spacing is not None:
        target = target.replace(spacing=(spacing,) * target.ndim)

    template, _ = load_template(template_path, target.spacing)
    if not np.allclose(target.spacing, template.spacing, atol=0.01):
        warnings.warn(
            f"Target and template spacings differ, {target.spacing} "
            f"and {template.spacing}."
        )

    return target, template


def crop_ratio(limit: float) -> Fraction:
    """Largest ratio of whole numbers up to 8 within ``limit``."""
    # Small numerators need little padding. The tolerance absorbs float rounding.
    ratios = (Fraction(p, q) for p in range(2, 9) for q in range(1, p))
    return max((r for r in ratios if r <= limit + 1e-6), default=Fraction(1))


def fourier_crop(
    density: "Density",
    mask: np.ndarray | None,
    ratio: Fraction,
    budget: int | None = None,
) -> tuple:
    """
    Density and its mask coarser by ``ratio``, the origin kept.

    Parameters
    ----------
    density : Density
        Density to crop, read a block at a time.
    mask : np.ndarray, optional
        Mask of ``density``, resampled by linear spline.
    ratio : Fraction
        Factor the spacing grows by.
    budget : int, optional
        Bytes the crop may hold in memory at once, the host's memory by default.

    Returns
    -------
    tuple
        The cropped density and mask.
    """
    from ..io.density import _linear_axis, _resample_blocks

    if ratio == 1:
        return density, mask

    if budget is None:
        from ..runtime.memory import host_memory

        budget = host_memory()

    # Even grids keep the anchors aligned.
    unit, coarse = 2 * ratio.numerator, 2 * ratio.denominator
    padded = tuple(-(-n // unit) * unit for n in density.shape)
    shape = tuple(n // unit * coarse for n in padded)
    keep = tuple(slice(0, -(-n * coarse // unit)) for n in density.shape)

    if mask is not None:
        linear = _linear_axis(float(ratio))
        mask = _resample_blocks(mask, shape, budget, padded=padded, op=linear)[keep]
    data = _resample_blocks(density.data, shape, budget, padded=padded)[keep]
    spacing = tuple(np.multiply(density.spacing, float(ratio)))
    return density.replace(data=data, spacing=spacing), mask


def fourier_crop_template(
    template: "Density", mask: np.ndarray | None, ratio: Fraction
) -> tuple:
    """Template and its mask coarser by ``ratio``, the anchor kept."""
    from ..io import Density

    if ratio == 1:
        return template, mask

    # Padded around the anchor so it stays on a voxel.
    unit = 2 * ratio.numerator
    shape = tuple(-(-n // unit) * unit for n in template.shape)
    if mask is not None:
        mask = Density(mask).resize_box(shape).data
    return fourier_crop(template.resize_box(shape), mask, ratio)


def print_density(
    name: str,
    density: Any,
    logger: logging.Logger,
    mask: str | None = None,
) -> None:
    """Report a density's shape, spacing and, if given, its mask state."""
    data = {
        "Shape": f"{', '.join(str(n) for n in density.shape)} (voxels)",
        "Spacing": format_quantity(density.spacing, "Å", collapse_equal=True),
    }
    if mask is not None:
        data["Mask"] = mask
    print_block(name=name, data=data, logger=logger)


def pose_table_on(
    pose_table: "PoseTable",
    frame: "Frame",
    source: str,
    logger: logging.Logger,
    scale: float = 1.0,
) -> "PoseTable":
    """Convert a pose table to voxels on ``frame``, warning about mixed tomograms."""
    columns = pose_table.columns
    names = columns.get("_rlnTomoName", columns.get("_rlnMicrographName"))
    if names is not None and len(np.unique(names)) > 1:
        logger.warning(
            f"{source} holds particles of {len(np.unique(names))} tomograms, which "
            "cannot be told apart and are all used. Subset the file if that is not "
            "intended."
        )

    own = pose_table.frame
    if own is not None and scale != 1.0:
        logger.warning(
            f"{source} records its target. --coordinate-scale {scale} scales its "
            "coordinates on top of that."
        )

    placed = pose_table.to_voxels(frame)
    if own is not None and own.spacing != frame.spacing:
        before = _format_spacing(own.spacing)
        after = _format_spacing(frame.spacing)
        if own.shape == frame.shape and own.origin == frame.origin:
            # A spacing correction on the same grid preserves voxel indices.
            logger.warning(
                f"{source} records {before} Å per voxel where the target states "
                f"{after}, on a grid with the same shape and origin. Using its "
                "voxels as they are."
            )
            placed = pose_table.to_voxels().replace(frame=frame)
        else:
            logger.info(f"Rescaling {source} from {before} to {after} Å per voxel.")

    if scale != 1.0:
        placed = placed.replace(translations=placed.translations * scale)
    return placed


def _mm_to_angstrom(value: float | None) -> float | None:
    return None if value is None else value * 1e7


def mask_states(score: str, template_mask: bool, target_mask: bool):
    """How the template and target masks enter ``score``, for the log."""
    from ..core.registry import SCORES
    from ..core.types import MaskPolicy

    def state(given: bool, used: bool) -> str | None:
        if not given:
            return None
        return "provided" if used else "provided, ignored by score"

    template_used = SCORES[score].mask_policy is not MaskPolicy.BOX
    return state(template_mask, template_used), state(target_mask, score == "MCC")


class _CompactInvocation:
    """Backport of the CPython 3.13 argparse option format."""

    def __init__(self, prog: str, max_help_position: int = 28, **kwargs):
        super().__init__(prog, max_help_position=max_help_position, **kwargs)

    def _format_action_invocation(self, action: argparse.Action) -> str:
        if not action.option_strings:
            return super()._format_action_invocation(action)

        # Old spellings still parse, but the help shows only current ones.
        aliases = getattr(action, "_pytme_aliases", ())
        current = [x for x in action.option_strings if x not in aliases]
        names = ", ".join(sorted(current, key=lambda x: x.startswith("--")))
        if action.nargs == 0:
            return names
        args = self._format_args(action, self._get_default_metavar_for_optional(action))
        return f"{names} {args}"


class HelpFormatter(_CompactInvocation, argparse.ArgumentDefaultsHelpFormatter):
    """Show defaults except None, False and empty lists."""

    def _get_help_string(self, action: argparse.Action) -> str:
        if action.default is None or action.default is False or action.default == []:
            return action.help
        return super()._get_help_string(action)


class RenamedAction(argparse.Action):
    """Single-valued flag whose aliases emit a FutureWarning."""

    def __init__(
        self,
        option_strings: Sequence[str],
        dest: str,
        deprecated: Sequence[str] | None = None,
        **kwargs,
    ):
        self.canonical = option_strings[0]
        self._pytme_aliases = set(
            option_strings[1:] if deprecated is None else deprecated
        )
        super().__init__(option_strings, dest, **kwargs)

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ):
        if option_string in self._pytme_aliases:
            warnings.warn(
                f"{option_string} is deprecated, use {self.canonical}.",
                FutureWarning,
            )
        setattr(namespace, self.dest, self.store(namespace, values))

    def store(self, namespace: argparse.Namespace, values: Any) -> Any:
        """The value to set for ``dest``."""
        return values


class AliasedAction(RenamedAction):
    """Accumulating flag whose aliases emit a FutureWarning."""

    def store(self, namespace: argparse.Namespace, values: Any) -> list:
        """Earlier values with ``values`` appended."""
        if not isinstance(values, list):
            values = [values]

        # A new list every time, so the parser's default is never mutated.
        return list(getattr(namespace, self.dest, None) or []) + values


def voxel_alias(
    parser: argparse.ArgumentParser, args: argparse.Namespace, old: str, new: str
):
    """Reject ``old`` together with ``new``, and warn that ``old`` is deprecated."""
    old_value = getattr(args, old.lstrip("-").replace("-", "_"))
    new_value = getattr(args, new.lstrip("-").replace("-", "_"))
    if old_value is None:
        return None
    if new_value is not None:
        parser.error(f"{old} and {new} set the same length, pass one.")
    warnings.warn(f"{old} is deprecated, use {new}, which is in Å.", FutureWarning)


def to_voxels(length: Any, spacing: Any) -> np.ndarray:
    """Lengths in Å as voxels, per axis when either is a sequence."""
    return np.round(np.divide(length, spacing), 6)
