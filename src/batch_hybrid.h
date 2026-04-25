#pragma once
#include "batch_gpu.cuh"

#include <cstddef>

namespace lis {

struct BatchHybridOptions {
    // Strictness — a query dispatches to CPU only if BOTH of:
    //   1. n >= tau_n_min           (small queries always stay on GPU)
    //   2. sortedness >= tau_sort   (only strongly-sorted queries bail)
    int   tau_n_min       = 1024;
    float tau_sort        = 0.90f;
    // Number of random pairs sampled per query to estimate sortedness.
    // 8 is plenty to separate random (~0.5 ± 0.18) from sorted (~1.0) at
    // the 0.9 tau threshold; classifier cost was dominating at Q=10^6+.
    int   sample_pairs    = 8;

    // If true, skip the classifier entirely and send every query to GPU.
    // Useful for probing raw GPU throughput on cells where the classifier
    // would otherwise route most work to CPU (sorted, near-sorted patterns).
    bool  force_gpu       = false;

    int   num_cpu_threads = 32;

    BatchGpuOptions gpu;

    int   verbose         = 0;
};

struct BatchHybridStats {
    size_t n_cpu_queries = 0;
    size_t n_gpu_queries = 0;
    double cpu_frac      = 0.0;

    double ms_classify   = 0;
    double ms_cpu        = 0;   // wall-clock of the CPU pool alone
    double ms_gpu        = 0;   // wall-clock of the GPU call alone
    double ms_total      = 0;   // end-to-end (= max(ms_cpu, ms_gpu) + overhead)

    BatchGpuStats gpu_stats;
};

// Dispatch a batch of LIS queries across CPU and GPU concurrently.
//   * Sortedness-sample classifier sends the strict minority (large AND
//     near-sorted queries) to a CPU thread pool running compute_lis_seq.
//   * Everything else goes to the GPU batched kernel.
//   * CPU pool and GPU call run on separate threads; wall-clock is the max.
//
// Buffer contract matches compute_lis_batch_gpu: h_data is the flat input,
// h_queries[i] describes where each query's input and dp output live.
// dp_out must be allocated to cover every queries[i].dp_offset + queries[i].n.
// k_per_query is optional.
void run_batch_hybrid(const val_t*      h_data,
                      const BatchQuery* h_queries,
                      size_t            num_queries,
                      rank_t*           h_dp_out,
                      rank_t*           h_k_per_query,
                      const BatchHybridOptions& opt = BatchHybridOptions{},
                      BatchHybridStats* stats = nullptr);

} // namespace lis
