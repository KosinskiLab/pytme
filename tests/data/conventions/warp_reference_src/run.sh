#!/bin/bash
set -euo pipefail
SRCDIR="$(cd "$(dirname "$0")" && pwd)"
exec python3 "$SRCDIR/generate.py" cpu
