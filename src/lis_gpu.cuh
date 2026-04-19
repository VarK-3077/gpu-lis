#pragma once
#include <cstddef>
#include <cstdint>

namespace lis {

using val_t  = int32_t;
using idx_t  = int32_t;
using rank_t = int32_t;

struct GpuOptions {
    // Absolute fallback: once the active array shrinks below this, move the
    // remainder to CPU.
    int   fallback_tau_abs = 4096;

    // Rolling-window thin fallback. After `fallback_window` rounds, compute
    // the mean of the last W rounds' `m_r` (elements removed). If it falls
    // below `fallback_tau_thin`, fall back to CPU. Single-round spikes like
    // [1, big, 1, big, ...] don't trigger false positives; sorted / nearly
    // sorted inputs where every round removes ~1 element trip it reliably.
    // Set fallback_tau_thin = 0 to disable.
    int   fallback_tau_thin = 256;
    int   fallback_window   = 4;

    bool  enable_fallback = true;
    int   verbose         = 0;  // 0: quiet, 1: summary, 2: per-round
};

struct GpuStats {
    int    rounds_total   = 0;   // k (max rank observed)
    int    rounds_on_gpu  = 0;
    size_t n_fallback     = 0;   // how many elements went to CPU tail
    double ms_h2d         = 0;
    double ms_gpu         = 0;
    double ms_fallback    = 0;   // CPU wall time
    double ms_d2h         = 0;
    double ms_total       = 0;
};

// Computes dp[i] = length of longest strictly-increasing subsequence of
// input ending at input[i]. Returns k = max(dp) = LIS length.
// input, dp_out: host arrays of size n.
rank_t compute_lis_gpu(const val_t* input, size_t n, rank_t* dp_out,
                       const GpuOptions& opt = GpuOptions{},
                       GpuStats* stats = nullptr);

} // namespace lis
