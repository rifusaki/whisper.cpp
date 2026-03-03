#!/bin/bash
# quantize-for-whisker.sh
#
# Produces a Q4_K-quantized GGML model from a full-precision (F16) source.
#
# Q4_K rationale for i5-8250U
# ----------------------------
# Transformer inference on a bandwidth-constrained CPU (i5-8250U: ~35 GB/s
# LPDDR3) is almost entirely memory-bound: the GPU-style compute is idle while
# waiting for weights to stream out of DRAM. Reducing weight size directly
# translates to faster inference.
#
#   Format   Size (large-v3-turbo)   vs F16    Notes
#   ------   ---------------------   ------    -----
#   F16      1.6 GB                  baseline  source model
#   Q8_0     834 MB                  -48%      near-lossless
#   Q5_0     548 MB                  -66%      good quality
#   Q4_K     ~415 MB                 -74%      ← target: K-quant calibration
#                                              gives better quality than Q4_0
#                                              at the same size
#   Q3_K     ~320 MB                 -80%      noticeable quality loss
#
# K-quants (Q4_K, Q5_K, Q3_K) compute per-block min/max statistics during
# quantization rather than using a single global scale, which significantly
# reduces quantization error at the same bit depth.
#
# Usage
# -----
#   ./scripts/quantize-for-whisker.sh [SOURCE_BIN] [OUTPUT_BIN]
#
#   SOURCE_BIN  Path to the F16 GGML model  (default: ../whisker/models/ggml-large-v3-turbo.bin)
#   OUTPUT_BIN  Path for the quantized file  (default: ../whisker/models/ggml-large-v3-turbo-q4_k.bin)

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WHISPER_ROOT="$SCRIPT_DIR/.."
QUANTIZE_BIN="$WHISPER_ROOT/build_go/bin/quantize"

# Default paths (relative to whisper.cpp root, sibling whisker/ project)
DEFAULT_SRC="$WHISPER_ROOT/../whisker/models/ggml-large-v3-turbo.bin"
DEFAULT_DST="$WHISPER_ROOT/../whisker/models/ggml-large-v3-turbo-q4_k.bin"

SRC="${1:-$DEFAULT_SRC}"
DST="${2:-$DEFAULT_DST}"

# Sanity checks
if [ ! -f "$QUANTIZE_BIN" ]; then
    echo "ERROR: quantize binary not found at $QUANTIZE_BIN"
    echo "       Run scripts/rebuild_optimized.sh first."
    exit 1
fi

if [ ! -f "$SRC" ]; then
    echo "ERROR: source model not found at $SRC"
    exit 1
fi

SRC_SIZE=$(du -sh "$SRC" | cut -f1)
echo "Source : $SRC ($SRC_SIZE)"
echo "Output : $DST"
echo "Format : q4_k"
echo ""

"$QUANTIZE_BIN" "$SRC" "$DST" q4_k

DST_SIZE=$(du -sh "$DST" | cut -f1)
echo ""
echo "Done."
echo "  Before: $SRC_SIZE"
echo "  After : $DST_SIZE"
