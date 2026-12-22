"""
Builder for optional transforms.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import argparse
import os
import signal
import site
import subprocess
import sys
import tempfile
from pathlib import Path

from . import (
    CORRELATE_HOST,
    HOST_SOURCE,
    KINDS,
    SOURCE,
    arch_flags,
    candidates,
    install_target,
    locate,
)


def _nvidia_roots() -> list[Path]:
    """Every ``site-packages/nvidia`` the interpreter can see."""
    bases = site.getsitepackages()

    # Python skips ~/.local inside a venv and otherwise searches it first.
    if site.ENABLE_USER_SITE:
        bases.insert(0, site.getusersitepackages())

    roots = []
    for base in bases:
        candidate = Path(base) / "nvidia"
        if candidate.is_dir():
            roots.append(candidate)
    return roots


def _find(subpath: str) -> Path | None:
    for root in _nvidia_roots():
        hit = root / subpath
        if hit.exists():
            return hit
    return None


def _versioned(lib_dir: Path, stem: str) -> str | None:
    """``-l:libfoo.so.N``, since the wheels ship no unversioned symlink."""
    for candidate in sorted(lib_dir.glob(f"{stem}.so*")):
        return f"-l:{candidate.name}"
    return None


def _flags() -> tuple[list[str], list[str]]:
    """Include and link flags from the NVIDIA wheels, else from ``CUDA_HOME``."""
    import jax

    includes = [f"-I{jax.ffi.include_dir()}"]
    links: list[str] = []

    # CUDA 13 wheels put every library under nvidia/cu13.
    wheels = {
        "cufft": ("cufft", "libcufft"),
        "cudart": ("cuda_runtime", "libcudart"),
        "nvrtc": ("cuda_nvrtc", "libnvrtc"),
    }
    missing = []
    for name, (package, stem) in wheels.items():
        for prefix in (package, "cu13"):
            inc_dir, lib_dir = _find(f"{prefix}/include"), _find(f"{prefix}/lib")
            flag = lib_dir and _versioned(lib_dir, stem)
            if inc_dir and flag:
                includes.append(f"-I{inc_dir}")
                links += [f"-L{lib_dir}", flag, f"-Wl,-rpath,{lib_dir}"]
                break
        else:
            missing.append(name)

    crt = _find("cuda_nvcc/include")
    if crt is not None:
        includes.append(f"-I{crt}")

    if missing:
        home = os.environ.get("CUDA_HOME") or os.environ.get("EBROOTCUDA")
        if not home:
            raise RuntimeError(
                f"No wheel found for {', '.join(missing)} and CUDA_HOME is unset. "
                "Install pytme[cuda12] or pytme[cuda13], or point CUDA_HOME at a "
                "CUDA toolkit."
            )
        includes.append(f"-I{home}/include")
        links += [
            f"-L{home}/lib64",
            "-lcufft",
            "-lcudart",
            "-lnvrtc",
            f"-Wl,-rpath,{home}/lib64",
        ]

    return includes, links


def command(output: Path, cxx: str | None = None) -> list[str]:
    """Compiler invocation that builds ``output``."""
    includes, links = _flags()
    return [
        cxx or os.environ.get("CXX", "c++"),
        "-O3",
        "-std=c++17",
        "-shared",
        "-fPIC",
        *includes,
        str(SOURCE),
        str(CORRELATE_HOST),
        "-o",
        str(output),
        *links,
        "-Wno-return-type",
    ]


def build(output: Path, cxx: str | None = None) -> subprocess.CompletedProcess:
    """
    Compile to ``output``. Compiler failures are returned, not raised.

    Raises
    ------
    RuntimeError
        If neither the CUDA wheels nor ``CUDA_HOME`` are found.
    """
    return subprocess.run(command(output, cxx), capture_output=True, text=True)


def command_host(output: Path, cxx: str | None = None) -> list[str]:
    """Compiler invocation that builds the host library."""
    import jax

    return [
        cxx or os.environ.get("CXX", "c++"),
        "-O3",
        "-std=c++17",
        "-shared",
        "-fPIC",
        "-pthread",
        *arch_flags(),
        f"-I{jax.ffi.include_dir()}",
        f"-I{HOST_SOURCE.parent}",
        str(HOST_SOURCE),
        "-o",
        str(output),
        "-Wno-return-type",
    ]


def build_host(output: Path, cxx: str | None = None) -> subprocess.CompletedProcess:
    """Compile the host library. Compiler failures are returned, not raised."""
    return subprocess.run(command_host(output, cxx), capture_output=True, text=True)


def kernel_includes() -> list[Path]:
    """
    Header directories NVRTC compiles the correlation kernel against.

    Raises
    ------
    RuntimeError
        If the cuFFTDx headers of ``nvidia-mathdx`` are missing.
    """
    mathdx = _find("mathdx/include")
    if mathdx is None:
        raise RuntimeError("No cuFFTDx headers found, install nvidia-mathdx.")

    # CUDA 13 moved libcu++ into include/cccl.
    found = [
        _find(sub)
        for sub in (
            "cuda_cccl/include",
            "cuda_runtime/include",
            "cu13/include",
            "cu13/include/cccl",
        )
    ]
    home = os.environ.get("CUDA_HOME") or os.environ.get("EBROOTCUDA")
    cuda = [Path(home) / "include", Path(home) / "include" / "cccl"] if home else []
    cutlass = mathdx.parent / "external" / "cutlass" / "include"
    return [mathdx, cutlass, *(d for d in found if d is not None), *cuda]


def correlate_missing() -> str | None:
    """What the fused correlation lacks on this install, or None."""
    if _find("mathdx/include") is None:
        return "no cuFFTDx headers, install nvidia-mathdx"
    return None


def check(kind: str) -> int:
    """Report one library's search paths and load status, returning an exit code."""
    from ..core import fourier

    if kind == "cuda":
        active = fourier._has_cuda()
        print(f"cuda visible   {'yes' if active else 'no'}")
    else:
        active = fourier._on_cpu()
        print(f"host library   {'on' if active else 'off, not the CPU backend'}")

    try:
        paths = candidates(kind)
    except ImportError as error:
        print(f"jaxlib         missing, {error}")
        return 1

    for path, label in zip(paths, ("installed", "cache"), strict=True):
        state = "present" if path.exists() else "absent"
        print(f"{label:<14} {state:<8} {path}")

    found = locate(kind)
    if found is None:
        print("\nNo library built. Run pytme-build to build one.")
        return 1

    # fourier declines the ffi path without a cache.
    from ..utils import cache

    if not cache.enabled():
        print(f"\nfound          {found}")
        print("loading        declined, PYTME_NO_COMPILE is set")
        return 1

    # Unused on this backend.
    if not active:
        print(f"\nfound          {found}")
        print("round trip     skipped, not used on this backend")
        return 0

    # Check roundtrip for library health.
    loader = fourier._cufft_inverse if kind == "cuda" else fourier._host_transforms
    loader.cache_clear()
    live = loader() is not None
    loader.cache_clear()
    print(f"\nloading        {found}")
    print(f"round trip     {'passed' if live else 'failed'}")
    return 0 if live else 1


def check_all() -> int:
    """Report both libraries; the exit code follows the one this machine would use."""
    from ..core import fourier

    codes = {}
    for kind in KINDS:
        print(f"[{kind}]")
        codes[kind] = check(kind)
        print()
    return codes["cuda" if fourier._has_cuda() else "host"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument(
        "--cxx",
        default=os.environ.get("CXX", "c++"),
        help="C++ compiler.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Report what is built and loadable, and exit non-zero if nothing is.",
    )
    args = parser.parse_args(argv)

    if args.check:
        return check_all()

    # Without it SIGTERM skips the cleanup of the scratch files below.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(128 + signal.SIGTERM))

    # The host library always builds; the cuFFT one needs the CUDA headers.
    failed = False
    for kind, compile in (("host", build_host), ("cuda", build)):
        try:
            output = install_target(kind)
            output.parent.mkdir(parents=True, exist_ok=True)

            # Running jobs load this path, so it only ever holds a finished library.
            fd, scratch = tempfile.mkstemp(suffix=".tmp", dir=output.parent)
            os.close(fd)
            scratch = Path(scratch)
            try:
                done = compile(scratch, args.cxx)
                if done.returncode == 0:
                    os.replace(scratch, output)
            finally:
                scratch.unlink(missing_ok=True)
        except RuntimeError as error:
            print(f"{kind}: skipped, {error}")
            continue
        except ImportError as error:
            raise SystemExit(str(error)) from None

        print(" ".join(done.args).replace(str(scratch), str(output)), "\n")
        if done.returncode != 0:
            sys.stderr.write(done.stderr)
            failed = True
            continue
        print(f"built {output}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
