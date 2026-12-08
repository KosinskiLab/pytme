#!/bin/bash
# Requires Linux, Warp native libraries, and a CUDA-capable GPU.
set -euo pipefail
SRCDIR="$(cd "$(dirname "$0")" && pwd)"
exec python3 "$SRCDIR/../warp_reference_src/generate.py" gpu
