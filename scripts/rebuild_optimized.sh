#!/bin/bash
set -e

# Go to whisper.cpp directory (path relative to this script's location)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

# Create/clean build_go directory
rm -rf build_go
mkdir -p build_go

# Configure with optimization flags for i5-8250U (AVX2, FMA, F16C, BMI2)
# Key optimizations:
#   - GGML_BMI2: Bit-manipulation instructions for quantized tensor ops (was missing!)
#   - GGML_BLAS + OpenBLAS: Accelerates matrix multiplications (encoder heavy)
#   - GGML_LLAMAFILE: Optimized SGEMM kernels for x86 (significant speedup)
#   - GGML_LTO: Link-time optimization for cross-module inlining
#   - GGML_NATIVE: Auto-detect and enable all supported CPU features
#   - -march=native: Compile with all native ISA extensions (includes BMI2, POPCNT, etc.)
#   - -ffast-math -fno-finite-math-only: Float opts without breaking NaN handling
cmake -S . -B build_go \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_NATIVE=ON \
    -DGGML_AVX=ON \
    -DGGML_AVX2=ON \
    -DGGML_FMA=ON \
    -DGGML_F16C=ON \
    -DGGML_BMI2=ON \
    -DGGML_BLAS=ON \
    -DGGML_BLAS_VENDOR=OpenBLAS \
    -DGGML_LLAMAFILE=ON \
    -DGGML_LTO=ON \
    -DGGML_OPENMP=ON \
    -DCMAKE_CXX_FLAGS="-O3 -march=native -mtune=native -ffast-math -fno-finite-math-only" \
    -DCMAKE_C_FLAGS="-O3 -march=native -mtune=native -ffast-math -fno-finite-math-only" \
    -DBUILD_SHARED_LIBS=OFF

# Build using cmake --build to avoid triggering the top-level Makefile
cmake --build build_go -j$(nproc)

echo "Whisper.cpp compilation complete."
