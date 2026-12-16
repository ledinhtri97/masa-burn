#!/usr/bin/env bash
# Put CUDA's libdevice where `--features cuda` can find it, without sudo and
# without touching the driver.
#
# Burn's CUDA backend (cubecl-cuda) compiles kernels at run time through LLVM's
# NVPTX target, inside the binary. The driver loads the PTX. The one CUDA file
# that is not in the driver is libdevice ($CUDA_PATH/nvvm/libdevice), the
# bitcode for math functions such as exp and erf. It comes from NVIDIA's
# `nvidia-cuda-nvcc-cu12` wheel. Any CUDA toolkit has it too: point CUDA_PATH
# at the toolkit instead.
#
#   tools/setup_cuda.sh            # installs to ~/.local/share/masa-burn/cuda-12.9
#   source tools/cuda_env.sh       # then build and run with --features cuda
set -euo pipefail

DEST="${1:-$HOME/.local/share/masa-burn/cuda-12.9}"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

uv venv --quiet --python 3.11 "$WORK/venv"
uv pip install --quiet --link-mode copy --python "$WORK/venv/bin/python" --target "$WORK/site" \
    "nvidia-cuda-nvcc-cu12==12.9.*"

rm -rf "$DEST"
mkdir -p "$DEST/nvvm"
cp -r "$WORK/site/nvidia/cuda_nvcc/nvvm/libdevice" "$DEST/nvvm/"
echo "libdevice in $DEST/nvvm/libdevice"
