"""
Optional compiled FFT transforms.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import os
import platform
from pathlib import Path

from ..utils import cache

__all__ = [
    "CORRELATE_HOST",
    "CORRELATE_SOURCE",
    "HOST_SOURCE",
    "KINDS",
    "SOURCE",
    "arch_flags",
    "build_target",
    "cache_dir",
    "candidates",
    "correlate_target",
    "filename",
    "install_target",
    "locate",
    "package_dir",
]

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "unnorm_fft.cc"
HOST_SOURCE = HERE / "host_fft.cc"
HOST_HEADER = HERE / "pocketfft_hdronly.h"
CORRELATE_SOURCE = HERE / "correlate.cu"
CORRELATE_HOST = HERE / "correlate.cc"

KINDS = ("cuda", "host")


def arch_flags() -> list[str]:
    """A fixed instruction set, so a library built on one node loads on an older one."""
    if platform.machine() in ("x86_64", "AMD64"):
        # x86-64-v3 feature by feature, as GCC <11 does not know the level.
        return [
            *("-mavx2", "-mbmi", "-mbmi2", "-mf16c", "-mfma", "-mlzcnt"),
            *("-mmovbe", "-mxsave", "-mpopcnt", "-mcx16", "-msahf"),
        ]
    return []


def filename(kind: str = "cuda") -> str:
    """Library filename, keyed on the jaxlib version and what is compiled in."""
    from hashlib import sha256

    import jaxlib

    if kind == "cuda":
        from .build import _flags

        hashed = sha256(SOURCE.read_bytes())
        hashed.update(CORRELATE_HOST.read_bytes())
        try:
            hashed.update(" ".join(sum(_flags(), [])).encode())
        except RuntimeError:
            pass
        digest = hashed.hexdigest()[:12]
        return f"{jaxlib.__version__}-{digest}.so"
    if kind == "host":
        hashed = sha256(HOST_SOURCE.read_bytes())
        hashed.update(HOST_HEADER.read_bytes())
        hashed.update(" ".join(arch_flags()).encode())
        digest = hashed.hexdigest()[:12]
        return f"{jaxlib.__version__}-host-{platform.machine()}-{digest}.so"
    raise ValueError(f"kind must be one of {KINDS}, got {kind!r}.")


def package_dir() -> Path:
    """Directory of the installed library."""
    return HERE


def cache_dir() -> Path:
    """Fallback directory when the package directory is not writable."""
    return cache.subdir("fft")


def candidates(kind: str = "cuda") -> list[Path]:
    """Library paths in order of preference."""
    name = filename(kind)
    return [package_dir() / name, cache_dir() / name]


def locate(kind: str = "cuda") -> Path | None:
    """The first existing library path, or None."""
    return next((path for path in candidates(kind) if path.exists()), None)


def build_target(kind: str = "cuda") -> Path:
    """Path of an on-demand build."""
    return cache_dir() / filename(kind)


def install_target(kind: str = "cuda") -> Path:
    """Path ``pytme-build`` writes to."""
    directory = package_dir()
    if not os.access(directory, os.W_OK):
        directory = cache_dir()
    return directory / filename(kind)


def correlate_target(length: int, arch: int) -> Path:
    """Cache path of the correlation kernel for a first-axis ``length`` and ``arch``."""
    from hashlib import sha256

    from .build import kernel_includes

    includes = kernel_includes()
    hashed = sha256(CORRELATE_SOURCE.read_bytes())
    hashed.update(" ".join(map(str, includes)).encode())
    hashed.update((includes[0] / "cufftdx" / "cufftdx_version.hpp").read_bytes())
    digest = hashed.hexdigest()[:12]
    return cache_dir() / f"correlate-{length}-sm{arch}-{digest}.cubin"
