#!/usr/bin/env bash
# Sweep across input sizes and patterns, emit CSV to stdout.
set -euo pipefail

BIN=${BIN:-./bench_lis}
REPS=${REPS:-3}
TAU=${TAU:-4096}

echo "n,pattern,k,ms_seq,ms_gpu,ms_gpu_nofb,speedup,rounds_gpu,n_fb,ms_h2d,ms_fb,verify"

for n in 10000 100000 1000000 10000000 100000000; do
    for p in random reverse sorted near; do
        # skip patterns that blow up sequential verify on huge n
        "$BIN" -n "$n" -p "$p" -r "$REPS" --tau "$TAU" --csv
    done
done
