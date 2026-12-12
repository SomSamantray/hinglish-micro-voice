#!/usr/bin/env bash
set -euo pipefail

# Cross-compile the zero-dependency C++17 runtime to WebAssembly SIMD (<= 0.70 MB target).
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${SCRIPT_DIR}/build_wasm"
mkdir -p "${OUT_DIR}"

if ! command -v em++ >/dev/null 2>&1; then
  echo "em++ (Emscripten) not found on PATH. Install emsdk and rerun to produce hmv_runtime.wasm." >&2
  exit 1
fi

em++ -std=c++17 -O3 -msimd128 -flto \
  -I"${SCRIPT_DIR}/include" \
  "${SCRIPT_DIR}/src/hmv_engine.cpp" \
  "${SCRIPT_DIR}/src/hmv_c_api.cpp" \
  -s WASM=1 \
  -s MODULARIZE=1 \
  -s EXPORT_ES6=1 \
  -s ALLOW_MEMORY_GROWTH=1 \
  -s EXPORTED_FUNCTIONS='["_hmv_create","_hmv_destroy","_hmv_load_module","_hmv_module_tensor_count","_hmv_set_vdna","_hmv_reset_stream","_hmv_synthesize_span","_hmv_synthesize_backchannel","_hmv_interrupt","_hmv_compile_vdna","_hmv_v2v_convert_frame","_hmv_resample_16k","_hmv_encode_mulaw_8k","_malloc","_free"]' \
  -s EXPORTED_RUNTIME_METHODS='["ccall","cwrap","HEAPF32","HEAPU8","HEAP32"]' \
  -o "${OUT_DIR}/hmv_runtime.mjs"

ls -lh "${OUT_DIR}/hmv_runtime.wasm"
