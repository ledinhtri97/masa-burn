# Source before building or running with `--features cuda`:
#
#   source tools/cuda_env.sh
#   cargo run --release --features cuda -p masa-burn --example video_demo -- clip.mp4
#
# Run time: CUDA_PATH must hold nvvm/libdevice (tools/setup_cuda.sh, or any
# CUDA toolkit). Build time: cudarc reads the CUDA API version from
# CUDARC_CUDA_VERSION instead of running `nvcc`, and llvm-sys needs the LLVM
# that `tracel-llvm-bundler` downloads for cubecl's PTX backend.
export CUDA_PATH="${CUDA_PATH:-$HOME/.local/share/masa-burn/cuda-12.9}"
export CUDARC_CUDA_VERSION="${CUDARC_CUDA_VERSION:-12090}"
export LLVM_SYS_231_PREFIX="${LLVM_SYS_231_PREFIX:-$HOME/.local/share/tracel/tracel-llvm-23.1.0-4}"
