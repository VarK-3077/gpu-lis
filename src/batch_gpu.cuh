#pragma once
#include "lis_gpu.cuh"

#include <cstddef>
#include <cstdint>

namespace lis {

// Per-query descriptor. All offsets are into flat host/device buffers.
// The caller arranges `data[]` and `dp[]` as concatenated per-query segments.
// `offset` should be 16-byte aligned (i.e. a multiple of 4 int32s) for
// coalesced vector loads in the kernel; the host harness is responsible for
// padding each query's segment up to the next multiple of 4.
struct BatchQuery {
    int offset;       // start index into flat data[]
    int n;            // logical length (<= TILE for Phase 1)
    int dp_offset;    // start index into flat dp[]
};

struct BatchGpuOptions {
    // Steal-batch size for the persistent work-stealing kernel. Larger values
    // reduce atomic pressure on the global counter at the cost of load-balance
    // granularity. 1 disables batching (one atomic per query).
    int  steal_chunk      = 8;

    // Grid sizing for the persistent kernel: `grid = grid_multiplier * numSMs`.
    int  grid_multiplier  = 2;

    // If true, launch with `grid = num_queries` and no atomics (each CTA
    // handles exactly one query, indexed by blockIdx.x). Cheaper on uniform
    // workloads; equivalent output to work-stealing.
    bool use_grid_strided = false;

    // Chunked-streaming controls. We split the batch into chunks that each
    // fit in `chunk_bytes` of device memory, then pipeline
    // H2D / kernel / D2H across `num_streams` CUDA streams with ping-pong
    // buffers. The pipeline overlaps PCIe with compute — at large Q the
    // H2D+D2H of 2× batch-sized buffers dominates, so hiding them behind
    // kernel launches is the main throughput lever.
    // chunk_bytes = 0 disables splitting (one chunk = whole batch).
    std::size_t chunk_bytes = std::size_t{1} << 30;   // 1 GB default
    int         num_streams = 2;                      // 1 disables pipelining

    int  verbose          = 0;
};

struct BatchGpuStats {
    double    ms_h2d         = 0;
    double    ms_kernel      = 0;
    double    ms_d2h         = 0;
    double    ms_total       = 0;
    int       num_queries    = 0;
    int       max_n          = 0;
    long long total_elements = 0;
    int       num_ctas       = 0;
    int       tile           = 0;   // which kernel variant was used
};

// Batched LIS on the GPU. Input layout:
//   `data[]`:  concatenated per-query arrays, each segment starting at
//              queries[q].offset with length queries[q].n.
//   `queries[num_queries]`: per-query descriptors.
// Output:
//   `dp_out[]`:      per-query dp arrays, laid out at queries[q].dp_offset.
//                    Must be allocated by the caller with total size at least
//                    max_{q} (queries[q].dp_offset + queries[q].n).
//   `k_per_query[]`: per-query LIS length = max(dp[q]); size num_queries.
//                    Nullable — pass nullptr to skip computing.
//
// All queries must satisfy n <= 2048 for Phase 1. Larger queries are
// handled by the single-query `compute_lis_gpu` one at a time (done by the
// host-side dispatcher, not by this function).
void compute_lis_batch_gpu(const val_t*      data,
                           const BatchQuery* queries,
                           size_t            num_queries,
                           rank_t*           dp_out,
                           rank_t*           k_per_query,       // nullable
                           const BatchGpuOptions& opt = BatchGpuOptions{},
                           BatchGpuStats*    stats = nullptr);

} // namespace lis
