"""Optional CPU/GPU Warp reference generation; normal tests use saved fixtures."""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import shutil
import socket
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONVENTIONS = HERE.parent


def capture(args: list[str], *, cwd: Path | None = None) -> str:
    return subprocess.run(
        args, check=True, capture_output=True, text=True, cwd=cwd
    ).stdout.rstrip("\n")


def require_file(path: Path) -> None:
    if not path.is_file():
        raise ValueError(f"Required file not found: {path}")


def main(mode: str) -> None:
    gpu = mode == "gpu"
    warp = Path(os.environ.get("WARP", str(Path.home() / "src/warp"))).resolve()
    build = Path(
        os.environ.get("BUILD", str(Path.home() / f"warp_{mode}_reference"))
    ).resolve()
    dotnet = shutil.which(os.environ.get("DOTNET", "dotnet"))
    if not dotnet:
        raise ValueError(".NET SDK executable not found; install .NET 8 or set DOTNET.")
    if not shutil.which("git"):
        raise ValueError("Required executable not found: git")
    require_file(warp / "WarpLib/WarpLib.csproj")
    if build == warp or warp in build.parents:
        raise ValueError("BUILD must be outside the Warp checkout.")
    if build == CONVENTIONS or CONVENTIONS in build.parents:
        raise ValueError("BUILD must be outside the committed conventions directory.")

    with (CONVENTIONS / "warp_reference.json").open() as stream:
        expected = json.load(stream)["provenance"]["warp_commit"]
    commit = capture(["git", "-C", str(warp), "rev-parse", "HEAD"])
    status = capture(
        [
            "git",
            "-C",
            str(warp),
            "--no-optional-locks",
            "status",
            "--porcelain",
            "--untracked-files=normal",
        ]
    )
    if commit != expected and os.environ.get("ALLOW_DIFFERENT_COMMIT") != "1":
        raise ValueError(
            f"Warp HEAD is {commit}; expected {expected}. "
            "Set ALLOW_DIFFERENT_COMMIT=1 to deliberately use another version."
        )
    if status:
        print(
            "warning: Warp checkout has local changes; recorded in provenance.",
            file=sys.stderr,
        )

    env = dict(os.environ, WARP=str(warp), DOTNET_CLI_TELEMETRY_OPTOUT="1")
    source = CONVENTIONS / "warp_ctf3d_src" if gpu else HERE
    assembly = "WarpCtf3D" if gpu else "WarpReference"
    driver = "AstigmatismCtfVolume.cs" if gpu else "Driver.cs"
    native = None
    params = None
    if gpu:
        if not sys.platform.startswith("linux"):
            raise ValueError(
                "The GPU generator requires Linux (the project targets linux-x64)."
            )
        native = Path(
            os.environ.get("WARP_NATIVE_DIR", str(warp / "Release/linux-x64"))
        ).resolve()
        require_file(native / "libNativeAcceleration.so")
        params = Path(os.environ.get("PARAMS", str(source / "params.txt"))).resolve()
        require_file(params)
        previous = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = str(native) + (
            os.pathsep + previous if previous else ""
        )

    # Stage the driver project so NuGet/build outputs never land in the fixture tree.
    project_dir = build / "driver"
    output_dir = build / "bin"
    project_dir.mkdir(parents=True, exist_ok=True)
    for name in (f"{assembly}.csproj", driver):
        shutil.copy2(source / name, project_dir / name)
    project = project_dir / f"{assembly}.csproj"
    sdk = capture([dotnet, "--version"], cwd=build)
    build_command = [
        dotnet,
        "build",
        str(project),
        "-c",
        "Release",
        "-v",
        "minimal",
        "--nologo",
        "--artifacts-path",
        str(build / "artifacts"),
        # This global property also overrides upstream projects' explicit OutputPath.
        f"-p:OutputPath={output_dir}{os.sep}",
    ]
    subprocess.run(build_command, check=True, env=env, cwd=build)
    output = build / ("warp_astigmatism_ctf3d.mrc" if gpu else "warp_reference.json")
    run_command = [dotnet, str(output_dir / f"{assembly}.dll")]
    run_command += [str(params), str(output)] if gpu else [commit, sdk, str(output)]
    subprocess.run(run_command, check=True, env=env, cwd=build)

    provenance = {
        "warp_repo": str(warp),
        "warp_commit": commit,
        "warp_expected_commit": expected,
        "warp_version_override": commit != expected,
        "warp_dirty": bool(status),
        "warp_git_status": status,
        "dotnet_sdk": sdk,
        "dotnet_path": dotnet,
        "host": socket.getfqdn(),
        "gpu_used": gpu,
        "build_command": shlex.join(build_command),
        "run_command": shlex.join(run_command),
        "build_dir": str(build),
    }
    if gpu:
        # No historical upstream revision is recorded in the existing NPZ fixture.
        # Use the CPU fixture's revision as the default pin for future generation.
        provenance.update(
            {
                "pin_source": "warp_reference.json (CPU fixture; historical GPU revision unknown)",
                "params_path": str(params),
                "params_sha256": hashlib.sha256(params.read_bytes()).hexdigest(),
                "native_library_dir": str(native),
                "native_library_sha256": hashlib.sha256(
                    (native / "libNativeAcceleration.so").read_bytes()
                ).hexdigest(),
                "native_library_note": "The managed source commit does not establish the native library's source revision.",
                "output_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
            }
        )
        metadata = output.with_suffix(".provenance.json")
        document = provenance
    else:
        metadata = output
        with output.open() as stream:
            document = json.load(stream)
        document["provenance"].update(provenance)
    with metadata.open("w") as stream:
        json.dump(document, stream, indent=2)
        stream.write("\n")
    print(f"wrote {output}")
    if gpu:
        print(f"wrote {metadata}")


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in {"cpu", "gpu"}:
        sys.exit("usage: generate.py {cpu|gpu}")
    try:
        main(sys.argv[1])
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        sys.exit(f"error: {error}")
