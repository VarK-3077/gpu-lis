#include "batch_hybrid.h"
#include "lis_cpu.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <random>
#include <thread>
#include <vector>

namespace lis {

namespace {

// Cheap upfront classifier. Returns sortedness in [0, 1]: fraction of sampled
// (i, j) pairs with i < j and a[i] < a[j]. ~1 for sorted, ~0 for reverse,
// ~0.5 for random. Hot loop uses a bit-mask reduction to avoid the (slow)
// std::uniform_int_distribution state machine, which turned out to dominate
// classifier time at Q=10^5+.
float sortedness_sample(const val_t* a, int n, int sample_pairs,
                        std::mt19937_64& rng) {
    if (n < 2) return 0.5f;
    const uint64_t nu = static_cast<uint64_t>(n);
    int ok = 0;
    int s  = 0;
    while (s < sample_pairs) {
        uint64_t r  = rng();
        int      i  = static_cast<int>((r & 0xFFFFFFFFULL) % nu);
        int      j  = static_cast<int>((r >> 32) % nu);
        if (i == j) continue;
        if (i > j) std::swap(i, j);
        if (a[i] < a[j]) ++ok;
        ++s;
    }
    return static_cast<float>(ok) / static_cast<float>(sample_pairs);
}

struct CpuPoolCtx {
    const val_t*      data;
    const BatchQuery* queries;
    const size_t*     cpu_ids;
    size_t            cpu_count;
    rank_t*           dp;
    rank_t*           k;           // nullable
    std::atomic<size_t> next;
};

void cpu_worker(CpuPoolCtx* ctx) {
    while (true) {
        size_t i = ctx->next.fetch_add(1, std::memory_order_relaxed);
        if (i >= ctx->cpu_count) return;
        size_t q = ctx->cpu_ids[i];
        const BatchQuery& qd = ctx->queries[q];
        rank_t kq = compute_lis_seq(ctx->data + qd.offset, qd.n,
                                    ctx->dp + qd.dp_offset);
        if (ctx->k) ctx->k[q] = kq;
    }
}

} // anonymous namespace

void run_batch_hybrid(const val_t*      h_data,
                      const BatchQuery* h_queries,
                      size_t            num_queries,
                      rank_t*           h_dp_out,
                      rank_t*           h_k_per_query,
                      const BatchHybridOptions& opt,
                      BatchHybridStats* stats) {
    BatchHybridStats st{};
    if (num_queries == 0) {
        if (stats) *stats = st;
        return;
    }

    auto wall0 = std::chrono::steady_clock::now();

    // ---- Classify ----
    auto cls0 = std::chrono::steady_clock::now();
    // Parallel sortedness pass: each query gets an independent, seed-stable
    // classification. We write a bool flag per query, then serially split
    // into the cpu/gpu queues (order-preserving).
    std::vector<uint8_t> to_cpu(num_queries, 0);
    #pragma omp parallel
    {
        // Per-thread RNG, seeded deterministically from query index within
        // the loop. This keeps classification reproducible regardless of
        // thread count.
        std::mt19937_64 rng;
        #pragma omp for schedule(static)
        for (long long q = 0; q < static_cast<long long>(num_queries); ++q) {
            const BatchQuery& qd = h_queries[q];
            if (qd.n >= opt.tau_n_min) {
                rng.seed(0xC0FFEEULL ^ static_cast<uint64_t>(q));
                float s = sortedness_sample(h_data + qd.offset, qd.n,
                                            opt.sample_pairs, rng);
                if (s >= opt.tau_sort) to_cpu[q] = 1;
            }
        }
    }

    std::vector<size_t>     cpu_ids;
    std::vector<BatchQuery> gpu_queries;
    std::vector<size_t>     gpu_orig_q;
    cpu_ids.reserve(num_queries / 16 + 1);
    gpu_queries.reserve(num_queries);
    gpu_orig_q.reserve(num_queries);

    for (size_t q = 0; q < num_queries; ++q) {
        if (to_cpu[q]) {
            cpu_ids.push_back(q);
        } else {
            gpu_queries.push_back(h_queries[q]);
            gpu_orig_q.push_back(q);
        }
    }
    auto cls1 = std::chrono::steady_clock::now();
    st.ms_classify = std::chrono::duration<double, std::milli>(cls1 - cls0).count();
    st.n_cpu_queries = cpu_ids.size();
    st.n_gpu_queries = gpu_queries.size();
    st.cpu_frac = num_queries > 0
                ? static_cast<double>(cpu_ids.size()) / num_queries : 0.0;

    if (opt.verbose >= 1) {
        std::fprintf(stderr,
                     "hybrid: classified %zu -> cpu, %zu -> gpu (cpu_frac=%.2f) "
                     "in %.3f ms\n",
                     st.n_cpu_queries, st.n_gpu_queries, st.cpu_frac,
                     st.ms_classify);
    }

    // ---- Spawn CPU pool (non-blocking) ----
    CpuPoolCtx ctx{};
    ctx.data      = h_data;
    ctx.queries   = h_queries;
    ctx.cpu_ids   = cpu_ids.data();
    ctx.cpu_count = cpu_ids.size();
    ctx.dp        = h_dp_out;
    ctx.k         = h_k_per_query;
    ctx.next.store(0);

    int T = opt.num_cpu_threads > 0 ? opt.num_cpu_threads : 1;
    if (ctx.cpu_count == 0) T = 0;  // no CPU work -> no pool

    std::vector<std::thread> pool;
    pool.reserve(T);
    auto cpu0 = std::chrono::steady_clock::now();
    for (int t = 0; t < T; ++t) pool.emplace_back(cpu_worker, &ctx);

    // ---- Launch GPU batch (blocking call) ----
    // GPU writes to its own dp staging buffer — compute_lis_batch_gpu
    // zero-initializes the full output via cudaMemset, then the final
    // D2H copy would clobber the CPU pool's writes to h_dp_out if we
    // passed h_dp_out directly. We scatter only the GPU queries' slots
    // back into h_dp_out after the CPU pool has joined.
    BatchGpuStats gst{};
    auto gpu0 = std::chrono::steady_clock::now();
    std::vector<rank_t> gpu_dp_staging;
    std::vector<rank_t> gpu_k_staging;
    if (!gpu_queries.empty()) {
        // Staging buffers sized from the GPU subset's own extents.
        int gpu_dp_extent = 0;
        for (const auto& qd : gpu_queries) {
            int e = qd.dp_offset + qd.n;
            if (e > gpu_dp_extent) gpu_dp_extent = e;
        }
        gpu_dp_staging.assign(gpu_dp_extent, 0);
        if (h_k_per_query) gpu_k_staging.assign(gpu_queries.size(), 0);

        compute_lis_batch_gpu(h_data,
                              gpu_queries.data(),
                              gpu_queries.size(),
                              gpu_dp_staging.data(),
                              h_k_per_query ? gpu_k_staging.data() : nullptr,
                              opt.gpu,
                              &gst);
    }
    auto gpu1 = std::chrono::steady_clock::now();
    st.ms_gpu    = std::chrono::duration<double, std::milli>(gpu1 - gpu0).count();
    st.gpu_stats = gst;

    // ---- Wait for CPU pool ----
    for (auto& th : pool) th.join();

    // ---- Scatter GPU results into the shared output buffers ----
    for (size_t i = 0; i < gpu_queries.size(); ++i) {
        const BatchQuery& qd = gpu_queries[i];
        std::copy(gpu_dp_staging.begin() + qd.dp_offset,
                  gpu_dp_staging.begin() + qd.dp_offset + qd.n,
                  h_dp_out + qd.dp_offset);
    }
    if (h_k_per_query) {
        for (size_t gi = 0; gi < gpu_orig_q.size(); ++gi) {
            h_k_per_query[gpu_orig_q[gi]] = gpu_k_staging[gi];
        }
    }
    auto cpu1 = std::chrono::steady_clock::now();
    st.ms_cpu = std::chrono::duration<double, std::milli>(cpu1 - cpu0).count();

    auto wall1 = std::chrono::steady_clock::now();
    st.ms_total = std::chrono::duration<double, std::milli>(wall1 - wall0).count();

    if (opt.verbose >= 1) {
        std::fprintf(stderr,
                     "hybrid: ms_total=%.3f (ms_cpu=%.3f ms_gpu=%.3f "
                     "classify=%.3f)\n",
                     st.ms_total, st.ms_cpu, st.ms_gpu, st.ms_classify);
    }

    if (stats) *stats = st;
}

} // namespace lis
