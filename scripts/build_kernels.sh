#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HIPCC="${HIPCC:-/opt/rocm/bin/hipcc}"
ARCH="${REDQUILL_HIP_ARCH:-gfx1150}"
SRC="$ROOT_DIR/crates/hip_ffi/kernels/inkling2.hip"
OUT="${1:-$ROOT_DIR/crates/hip_ffi/kernels/inkling2.hsaco}"

"$HIPCC" --genco --offload-arch="$ARCH" -O3 -fno-math-errno -fno-trapping-math "$SRC" -o "$OUT"
