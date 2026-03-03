#!/bin/bash
set -e

# Go to whisper.cpp directory (path relative to this script's location)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

# Intel MKL paths (installed via intel-oneapi-mkl-devel)
MKL_ROOT=/opt/intel/oneapi/mkl/latest
MKL_LIB="$MKL_ROOT/lib/intel64"
MKL_INCLUDE="$MKL_ROOT/include"

if [ ! -f "$MKL_LIB/libmkl_core.so" ]; then
    echo "ERROR: Intel MKL not found at $MKL_ROOT"
    echo "       Install with: sudo apt install intel-oneapi-mkl-devel"
    exit 1
fi

# Expose MKLROOT so CMake's FindBLAS can locate the libraries
export MKLROOT="$MKL_ROOT"

# Create/clean build_go directory
rm -rf build_go
mkdir -p build_go

# Configure with optimization flags for i5-8250U
#
# Key changes vs. original OpenBLAS build:
#   - GGML_BLAS_VENDOR=Intel10_64lp_seq: Use Intel MKL in sequential (single-thread)
#     mode. GGML's own OpenMP manages the core parallelism across all 4 physical
#     cores; MKL just provides the hand-optimised Intel-native GEMM/BLAS kernels
#     without spinning up a competing thread pool (which caused thrashing with
#     OpenBLAS whose default is to use all cores independently of OpenMP).
#
#   - CMAKE_LIBRARY_PATH / CMAKE_INCLUDE_PATH: point CMake to the MKL install
#     so FindBLAS resolves libmkl_intel_lp64 / libmkl_sequential / libmkl_core.
#
# Retained from previous build:
#   - GGML_BMI2=ON:      i5-8250U has BMI2; enables optimised quantised-tensor kernels
#   - GGML_LLAMAFILE=ON: hand-written AVX2 SGEMM kernels (complements MKL)
#   - GGML_LTO=ON:       link-time optimisation for cross-module inlining
#   - GGML_NATIVE=ON:    -march=native detects all available ISA extensions
#   - -ffast-math -fno-finite-math-only: float opts without breaking NaN handling
cmake -S . -B build_go \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_NATIVE=ON \
    -DGGML_AVX=ON \
    -DGGML_AVX2=ON \
    -DGGML_FMA=ON \
    -DGGML_F16C=ON \
    -DGGML_BMI2=ON \
    -DGGML_BLAS=ON \
    -DGGML_BLAS_VENDOR=Intel10_64lp_seq \
    -DGGML_LLAMAFILE=ON \
    -DGGML_LTO=ON \
    -DGGML_OPENMP=ON \
    -DCMAKE_LIBRARY_PATH="$MKL_LIB" \
    -DCMAKE_INCLUDE_PATH="$MKL_INCLUDE" \
    -DCMAKE_CXX_FLAGS="-O3 -march=native -mtune=native -ffast-math -fno-finite-math-only" \
    -DCMAKE_C_FLAGS="-O3 -march=native -mtune=native -ffast-math -fno-finite-math-only" \
    -DBUILD_SHARED_LIBS=OFF

# Build using cmake --build to avoid triggering the top-level Makefile
cmake --build build_go -j$(nproc)

echo "Whisper.cpp compilation complete (MKL sequential)."
