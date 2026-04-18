#pragma once
#include "lis_gpu.cuh"

namespace lis {

// Sequential O(n log n) patience sort. Computes dp[i] = LIS length ending at i.
// Returns k = max(dp).
rank_t compute_lis_seq(const val_t* input, size_t n, rank_t* dp_out);

// CPU tail for the adaptive hybrid. Given the remaining active values in
// their original sequence order and their original indices, finish the LIS
// computation. `round_offset` is the next round number to assign (i.e., the
// first prefix-min of the remainder gets dp = round_offset). Writes results
// into dp_out at the original indices. Returns max rank seen overall.
rank_t continue_lis_cpu(const val_t* act_vals, const idx_t* act_idx,
                        size_t m, rank_t round_offset, rank_t* dp_out);

} // namespace lis
