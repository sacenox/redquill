#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HIPCC="${HIPCC:-/opt/rocm/bin/hipcc}"
ARCH="${REDQUILL_HIP_ARCH:-gfx1150}"

emit_inc() {
    local src="$1"
    local dst="$2"
    local sym="$3"
    python3 - "$src" "$dst" "$sym" <<'PY'
import os, sys

src, dst, sym = sys.argv[1], sys.argv[2], sys.argv[3]
with open(src, "rb") as f:
    data = f.read()
if not data:
    raise SystemExit(f"error: compiled HSACO '{src}' is empty")

tmp = dst + ".tmp"
with open(tmp, "w", encoding="ascii") as out:
    out.write(f"static const uint8_t {sym}[] = {{\n")
    for i in range(0, len(data), 16):
        chunk = data[i:i + 16]
        out.write("    " + ", ".join(f"0x{b:02x}" for b in chunk) + ",\n")
    out.write("};\n")
    out.write(f"static const size_t {sym}_len = {len(data)}u;\n")

os.replace(tmp, dst)
PY
}

SRC="$ROOT_DIR/crates/hip_ffi/kernels/inkling2.hip"
OUT="${1:-$ROOT_DIR/crates/hip_ffi/kernels/inkling2.hsaco}"
INC="${2:-$ROOT_DIR/crates/hip_ffi/c/inkling2_hsaco.inc}"

"$HIPCC" --genco --offload-arch="$ARCH" -O3 -fno-math-errno -fno-trapping-math "$SRC" -o "$OUT"
emit_inc "$OUT" "$INC" "g_embedded_hsaco"

VSRC="$ROOT_DIR/crates/hip_ffi/kernels/vision.hip"
VOUT="$ROOT_DIR/crates/hip_ffi/kernels/vision.hsaco"
VINC="$ROOT_DIR/crates/hip_ffi/c/vision_hsaco.inc"

"$HIPCC" --genco --offload-arch="$ARCH" -O3 -fno-math-errno -fno-trapping-math "$VSRC" -o "$VOUT"
emit_inc "$VOUT" "$VINC" "g_embedded_vision_hsaco"
