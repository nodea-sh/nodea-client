#!/usr/bin/env bash
# Builds the headless node for Linux x86_64 with one GPU backend and packs it:
#
#   packaging/linux/nodea-node/build_release.sh vulkan|cuda VERSION BACKEND API_URL OUTDIR
#
# OUTDIR gets nodea-node-linux-x86_64-<gpu>.tar.gz and, for vulkan, the
# Debian package nodea-node_<VERSION>_amd64.deb (see build_deb.sh).
#
# vulkan needs the Vulkan SDK (glslc, headers); the binary needs the
# system's Vulkan loader (libvulkan1). cuda needs the CUDA toolkit
# (CUDA_PATH, default /usr/local/cuda); the binary needs the CUDA 12
# runtime and cuBLAS libraries, and the NVIDIA driver.
set -euo pipefail

if [ "$#" -ne 5 ]; then
  echo "usage: $(basename "$0") vulkan|cuda VERSION BACKEND API_URL OUTDIR" >&2
  exit 2
fi
GPU=$1
VERSION=$2
BACKEND=$3
API_URL=$4
OUTDIR=$5
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
TARGET=x86_64-unknown-linux-gnu

case "$GPU" in
  vulkan) ;;
  cuda)
    # llama.cpp's CUDA backend is linked statically, but the CUDA libraries
    # it calls are not named by its build script. Target-only flags, so the
    # build scripts (run on this machine, with no driver) do not link them.
    CUDA_PATH=${CUDA_PATH:-/usr/local/cuda}
    export CUDA_PATH
    export PATH="$CUDA_PATH/bin:$PATH"
    export CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS="-L native=$CUDA_PATH/lib64 -L native=$CUDA_PATH/lib64/stubs -l dylib=cudart -l dylib=cublas -l dylib=cublasLt -l dylib=cuda"
    ;;
  *)
    echo "unknown GPU backend: $GPU" >&2
    exit 2
    ;;
esac

mkdir -p "$OUTDIR"
OUTDIR=$(cd "$OUTDIR" && pwd)

cd "$REPO/src-tauri"
cargo build --release --locked --target "$TARGET" -p nodea-node --bin nodea-node --features "$GPU"
BINARY="$REPO/src-tauri/target/$TARGET/release/nodea-node"
ldd "$BINARY"

mkdir -p "$OUTDIR"
"$HERE/build_tarball.sh" "$BINARY" "$OUTDIR/nodea-node-linux-x86_64-$GPU.tar.gz"
if [ "$GPU" = vulkan ]; then
  "$HERE/build_deb.sh" "$BINARY" "$VERSION" "$BACKEND" "$API_URL" "$OUTDIR/nodea-node_${VERSION}_amd64.deb"
fi
