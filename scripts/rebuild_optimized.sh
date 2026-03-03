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
# Threading model for Intel MKL + GGML OpenMP:
#
#   GGML's BLAS backend issues a single cblas_sgemm call for each large
#   matrix multiplication (the encoder's dominant operation). With the
#   previous Intel10_64lp_seq build, MKL was limited to 1 thread per BLAS
#   call — all of GGML's OpenMP threads were idle while one core did the
#   heavy lifting. That made us slower than OpenBLAS had been.
#
#   Fix: Intel10_64lp (threaded MKL) + MKL_THREADING_LAYER=GNU at runtime.
#   GNU threading layer tells MKL to use libgomp (the same GNU OpenMP runtime
#   that GGML uses) rather than its own libiomp5. Result: one shared thread
#   pool, no double-scheduling, full 4-core parallelism for both GGML tensor
#   ops and MKL GEMM kernels. OMP_NUM_THREADS=4 caps it at physical cores.
#   Both env vars are set in whisker's main.go before any MKL initialisation.
#
# Other flags retained from previous build:
#   - GGML_BMI2=ON:      i5-8250U has BMI2; optimised quantised-tensor kernels
#   - GGML_LLAMAFILE=ON: hand-written AVX2 SGEMM kernels alongside MKL
#   - GGML_LTO=ON:       link-time optimisation for cross-module inlining
#   - GGML_NATIVE=ON:    -march=native detects all available ISA extensions
#   - -ffast-math -fno-finite-math-only: float opts without breaking NaN handling
# CMake's FindBLAS has no vendor name for "MKL + GNU threading layer".
# Bypass the vendor search entirely by pre-setting BLAS_FOUND and
# BLAS_LIBRARIES with the exact gnu_thread triple we want:
#   libmkl_intel_lp64  — LP64 interface (32-bit integers, 64-bit pointers)
#   libmkl_gnu_thread  — threading layer that uses libgomp (GNU OpenMP)
#                        same runtime as GGML → one shared thread pool
#   libmkl_core        — computational kernels (AVX2/FMA paths on Kaby Lake)
MKL_LIBS="${MKL_LIB}/libmkl_intel_lp64.so;${MKL_LIB}/libmkl_gnu_thread.so;${MKL_LIB}/libmkl_core.so;-lgomp;-lpthread;-lm;-ldl"

cmake -S . -B build_go \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_NATIVE=ON \
    -DGGML_AVX=ON \
    -DGGML_AVX2=ON \
    -DGGML_FMA=ON \
    -DGGML_F16C=ON \
    -DGGML_BMI2=ON \
    -DGGML_BLAS=ON \
    -DBLAS_FOUND=ON \
    -DBLAS_LIBRARIES="$MKL_LIBS" \
    -DBLAS_INCLUDE_DIRS="$MKL_INCLUDE" \
    -DGGML_LLAMAFILE=ON \
    -DGGML_LTO=ON \
    -DGGML_OPENMP=ON \
    -DCMAKE_LIBRARY_PATH="$MKL_LIB" \
    -DCMAKE_CXX_FLAGS="-O3 -march=native -mtune=native -ffast-math -fno-finite-math-only" \
    -DCMAKE_C_FLAGS="-O3 -march=native -mtune=native -ffast-math -fno-finite-math-only" \
    -DBUILD_SHARED_LIBS=OFF

# Build using cmake --build to avoid triggering the top-level Makefile
cmake --build build_go -j$(nproc)

echo "Whisper.cpp compilation complete (MKL threaded, GNU OpenMP layer)."
