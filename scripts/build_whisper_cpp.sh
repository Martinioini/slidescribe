#!/usr/bin/env bash
# Build whisper.cpp into third_party/ with the best GPU backend available.
#   ./scripts/build_whisper_cpp.sh            # auto-detect
#   ./scripts/build_whisper_cpp.sh vulkan     # force: cuda | hip | vulkan | metal | cpu
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$ROOT/third_party/whisper.cpp"
mkdir -p "$ROOT/third_party"
[ -d "$SRC" ] || git clone --depth 1 https://github.com/ggml-org/whisper.cpp "$SRC"

backend="${1:-auto}"
if [ "$backend" = auto ]; then
  if [ "$(uname)" = Darwin ]; then backend=metal
  elif command -v nvcc >/dev/null || [ -x /usr/local/cuda/bin/nvcc ]; then backend=cuda
  elif [ -x /opt/rocm/bin/hipcc ]; then backend=hip
  elif command -v glslc >/dev/null && [ -f /usr/include/vulkan/vulkan.h ]; then backend=vulkan
  else backend=cpu; fi
fi
echo ">> building whisper.cpp with backend: $backend"

flags=(-DCMAKE_BUILD_TYPE=Release)
case "$backend" in
  cuda)   flags+=(-DGGML_CUDA=ON) ;;
  vulkan) flags+=(-DGGML_VULKAN=ON) ;;
  metal)  flags+=(-DGGML_METAL=ON) ;;
  hip)
    # GPU architecture, e.g. gfx1030 (RX 6000), gfx1100 (RX 7000). Override with AMDGPU_TARGETS=...
    arch="${AMDGPU_TARGETS:-$(/opt/rocm/bin/rocminfo 2>/dev/null | grep -m1 -o 'gfx[0-9a-f]*' || echo gfx1030)}"
    export HIPCXX=/opt/rocm/llvm/bin/clang HIP_PATH=/opt/rocm
    flags+=(-DGGML_HIP=ON -DAMDGPU_TARGETS="$arch") ;;
  cpu) ;;
  *) echo "unknown backend $backend"; exit 1 ;;
esac

cmake -S "$SRC" -B "$SRC/build" "${flags[@]}"
cmake --build "$SRC/build" -j"$(nproc 2>/dev/null || sysctl -n hw.ncpu)" --config Release
echo ">> done: $SRC/build/bin/whisper-cli"
