#!/bin/bash
# Regenerate reference values using an external, read-only AreTomo3 checkout.
set -euo pipefail

ARETOMO3="${ARETOMO3:-$HOME/src/AreTomo3}"
BUILD="${BUILD:-$HOME/aretomo3_reference}"
CUDA_HOME="${CUDA_HOME:-${EBROOTCUDA:-}}"
CXX="${CXX:-g++}"
ALLOW_DIFFERENT_COMMIT="${ALLOW_DIFFERENT_COMMIT:-0}"
SRCDIR="$(cd "$(dirname "$0")" && pwd)"

fail() { printf 'error: %s\n' "$*" >&2; exit 1; }

for tool in git python3 "$CXX"; do
  command -v "$tool" >/dev/null || fail "Required executable not found: $tool"
done

[[ -d "$ARETOMO3" ]] || fail "Set ARETOMO3 to an AreTomo3 checkout (not found: $ARETOMO3)."
[[ -n "$CUDA_HOME" ]] || fail "Set CUDA_HOME to a CUDA toolkit containing include/cuda.h and include/cufft.h."
for header in cuda.h cufft.h; do
  [[ -f "$CUDA_HOME/include/$header" ]] || fail "Missing CUDA header: $CUDA_HOME/include/$header"
done

ARETOMO3="$(cd "$ARETOMO3" && pwd)"
CUDA_HOME="$(cd "$CUDA_HOME" && pwd)"

# Use the version that produced the committed fixture, unless explicitly overridden.
EXPECTED_COMMIT="$(python3 - "$SRCDIR/../aretomo3_reference.json" <<'PYEOF'
import json
import sys

with open(sys.argv[1]) as stream:
    print(json.load(stream)["provenance"]["aretomo3_git_head"])
PYEOF
)"

ACTUAL_COMMIT="$(git -C "$ARETOMO3" rev-parse HEAD)"
CHECKOUT_STATUS="$(git -C "$ARETOMO3" --no-optional-locks status --porcelain --untracked-files=normal)"
if [[ "$ACTUAL_COMMIT" != "$EXPECTED_COMMIT" ]]; then
  [[ "$ALLOW_DIFFERENT_COMMIT" == 1 ]] || fail "AreTomo3 HEAD is $ACTUAL_COMMIT; expected $EXPECTED_COMMIT. Set ALLOW_DIFFERENT_COMMIT=1 to deliberately use another version."
fi

if [[ -n "$CHECKOUT_STATUS" ]]; then
  printf 'warning: AreTomo3 checkout has local changes; these will be recorded in provenance.\n' >&2
fi

SOURCES=(
  "$ARETOMO3/DataUtil/CCtfParam.cpp"
  "$ARETOMO3/AreTomo/FindCtf/CTiltInducedZ.cpp"
  "$ARETOMO3/AreTomo/FindCtf/CCtfTheory.cpp"
)
for file in "${SOURCES[@]}" \
  "$ARETOMO3/DataUtil/CDataUtilInc.h" \
  "$ARETOMO3/AreTomo/FindCtf/CFindCtfInc.h"; do
  [[ -f "$file" ]] || fail "Missing AreTomo3 source/header: $file"
done

mkdir -p "$BUILD"
BUILD="$(cd "$BUILD" && pwd)"
FLAGS=(-O0 -std=c++17 "-I$CUDA_HOME/include" "-I$ARETOMO3" "-I$ARETOMO3/LibSrc/Include")
OBJS=()
for file in "${SOURCES[@]}"; do
  obj="$BUILD/$(basename "$file" .cpp).o"
  "$CXX" -c "${FLAGS[@]}" "$file" -o "$obj"
  OBJS+=("$obj")
done

"$CXX" -c "${FLAGS[@]}" "$SRCDIR/reference_main.cpp" -o "$BUILD/reference_main.o"
"$CXX" -o "$BUILD/reference" "$BUILD/reference_main.o" "${OBJS[@]}" -lm
"$BUILD/reference" > "$BUILD/core.json"

# Pass values as arguments: paths and compiler flags must never become Python code.
python3 - "$BUILD" "$ARETOMO3" "$CUDA_HOME" "$CXX" "$EXPECTED_COMMIT" \
  "$ACTUAL_COMMIT" "$CHECKOUT_STATUS" "$SRCDIR" "${FLAGS[@]}" <<'PYEOF'
import json
from pathlib import Path
import shlex
import shutil
import socket
import subprocess
import sys

build, aretomo3, cuda, cxx, expected, actual, status, srcdir, *flags = sys.argv[1:]
build = Path(build)
with (build / "core.json").open() as stream:
    core = json.load(stream)
sources = [
    str(Path(aretomo3) / relative)
    for relative in (
        "DataUtil/CCtfParam.cpp",
        "AreTomo/FindCtf/CTiltInducedZ.cpp",
        "AreTomo/FindCtf/CCtfTheory.cpp",
    )
]
objects = [str(build / (Path(source).stem + ".o")) for source in sources]
core["provenance"] = {
    "aretomo3_path": aretomo3,
    "aretomo3_git_head": actual,
    "aretomo3_expected_git_head": expected,
    "aretomo3_version_override": actual != expected,
    "aretomo3_dirty": bool(status),
    "aretomo3_git_status": status,
    "host": socket.getfqdn(),
    "cuda_root": cuda,
    "nvcc_used": False,
    "gpu_used": False,
    "compiler": subprocess.run(
        [cxx, "--version"], check=True, capture_output=True, text=True
    ).stdout.splitlines()[0],
    "compiler_path": shutil.which(cxx),
    "compile_commands": [
        shlex.join([cxx, "-c", *flags, source, "-o", obj])
        for source, obj in zip(
            [*sources, str(Path(srcdir) / "reference_main.cpp")],
            [*objects, str(build / "reference_main.o")],
        )
    ],
    "link_command": shlex.join([
        cxx, "-o", str(build / "reference"), str(build / "reference_main.o"),
        *objects, "-lm",
    ]),
    "aretomo3_sources_compiled": sources,
    "driver_source": "tests/data/conventions/aretomo3_reference_src/reference_main.cpp",
    "build_dir": str(build),
    "notes": [
        "Reference methods use AreTomo3's compiled code; no implementation was transcribed.",
        "The generator does not modify the AreTomo3 checkout.",
        "CCtfTheory uses its host-side evaluator; no GPU kernel is used.",
        "CUDA headers are required by the upstream headers; no CUDA compiler or GPU is needed.",
    ],
}
output = build / "aretomo3_reference.json"
with output.open("w") as stream:
    json.dump(core, stream, indent=1)
    stream.write("\n")
print("wrote", output)
PYEOF
