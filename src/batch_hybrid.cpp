#include "batch_hybrid.h"
#include "lis_cpu.h"
#include "pool.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <memory>
#include <random>
#include <thread>
#include <vector>

namespace lis {

namespace {

// Cheap upfront classifier. Returns sortedness in [0, 1]: fraction of sampled
// (i, j) pairs with i < j and a[i] < a[j]. ~1 for sorted, ~0 for reverse,
// ~0.5 for random. Hot loop uses a modulo-based reduction to avoid the (slow)
// std::uniform_int_distribution state machine, which turned out to dominate
// classifier time at Q=10^5+.
float sortedness_sample(const val_t* a, int n, int sample_pairs,
                        std::mt19937_64& rng) {
    if (n < 2) return 0.5f;
    const uint64_t nu = static_cast<uint64_t>(n);
    int ok = 0;
    int s  = 0;
    while (s < sample_pairs) {
        uint64_t r = rng();
        int      i = static_cast<int>((r & 0xFFFFFFFFULL) % nu);
        int      j = static_cast<int>((r >> 32) % nu);
        if (i == j) continue;
        if (i > j) std::swap(i, j);
        if (a[i] < a[j]) ++ok;
        ++s;
    }
    return static_cast<float>(ok) / static_cast<float>(sample_pairs);
}

// Thread-local scratch + persistent pool. Created on first call from a
// given thread, reused across subsequent calls. Since bench_lis and
// batch_bench are single-threaded drivers, in practice this creates exactly
// one pool per process.
struct HybridScratch {
    std::vector<std::uint8_t>   to_cpu;
    std::vector<std::size_t>    cpu_ids;
    std::vector<BatchQuery>     gpu_queries;
    std::vector<std::size_t>    gpu_orig_q;
    std::vector<rank_t>         gpu_dp_staging;
    std::vector<rank_t>         gpu_k_staging;

    std::unique_ptr<PersistentPool> pool;
    int pool_threads = 0;

    PersistentPool* get_pool(int T) {
        if (!pool || pool_threads != T) {
            pool.reset();
            pool = std::unique_ptr<PersistentPool>(new PersistentPool(T));
            pool_threads = T;
        }
        return pool.get();
    }
};

HybridScratch& hybrid_scratch() {
    static thread_local HybridScratch sc;
    return sc;
}

} // anonymous namespace

void run_batch_hybrid(const val_t*              h_data,
                      const BatchQuery*         h_queries,
                      size_t                    num_queries,
                      rank_t*                   h_dp_out,
                      rank_t*                   h_k_per_query,
                      const BatchHybridOptions& opt,
                      BatchHybridStats*         stats) {
    BatchHybridStats st{};
    if (num_queries == 0) {
        if (stats) *stats = st;
        return;
    }

    auto& sc = hybrid_scratch();
    PersistentPool* pool = sc.get_pool(std::max(1, opt.num_cpu_threads));

    auto wall0 = std::chrono::steady_clock::now();

    // ---- Phase 1: CLASSIFY (parallel over queries) ----
    auto cls0 = std::chrono::steady_clock::now();
    sc.to_cpu.assign(num_queries, 0);

    pool->parallel_for(num_queries, [&](std::size_t q) {
        const BatchQuery& qd = h_queries[q];
        if (qd.n < opt.tau_n_min) return;        // keep on GPU
        std::mt19937_64 rng(0xC0FFEEULL ^ static_cast<uint64_t>(q));
        float s = sortedness_sample(h_data + qd.offset, qd.n,
                                    opt.sample_pairs, rng);
        if (s >= opt.tau_sort) sc.to_cpu[q] = 1;
    });

    auto part0 = std::chrono::steady_clock::now();
    sc.cpu_ids.clear();
    sc.gpu_queries.clear();
    sc.gpu_orig_q.clear();
    sc.cpu_ids.reserve(num_queries / 16 + 1);
    sc.gpu_queries.reserve(num_queries);
    sc.gpu_orig_q.reserve(num_queries);
    for (std::size_t q = 0; q < num_queries; ++q) {
        if (sc.to_cpu[q]) {
            sc.cpu_ids.push_back(q);
        } else {
            sc.gpu_queries.push_back(h_queries[q]);
            sc.gpu_orig_q.push_back(q);
        }
    }
    auto part1 = std::chrono::steady_clock::now();
    double ms_partition =
        std::chrono::duration<double, std::milli>(part1 - part0).count();
    auto cls1 = std::chrono::steady_clock::now();
    st.ms_classify   = std::chrono::duration<double, std::milli>(cls1 - cls0).count();
    st.n_cpu_queries = sc.cpu_ids.size();
    st.n_gpu_queries = sc.gpu_queries.size();
    st.cpu_frac      = num_queries > 0
                     ? static_cast<double>(sc.cpu_ids.size()) / num_queries : 0.0;

    if (opt.verbose >= 1) {
        std::fprintf(stderr,
                     "hybrid: classified %zu -> cpu, %zu -> gpu "
                     "(cpu_frac=%.2f) in %.3f ms\n",
                     st.n_cpu_queries, st.n_gpu_queries, st.cpu_frac,
                     st.ms_classify);
    }

    // ---- Phase 3a: CPU pool fires asynchronously via the persistent pool.
    // We want CPU work to run concurrently with the GPU call. parallel_for
    // is blocking, so we drive it from a helper std::thread while the main
    // thread dispatches the GPU kernel. The CPU worker threads themselves
    // are the persistent pool's threads — this helper is just the "coordinator".
    auto cpu0 = std::chrono::steady_clock::now();
    std::thread cpu_driver;
    if (!sc.cpu_ids.empty()) {
        cpu_driver = std::thread([&] {
            pool->parallel_for(sc.cpu_ids.size(), [&](std::size_t i) {
                std::size_t      q  = sc.cpu_ids[i];
                const BatchQuery& qd = h_queries[q];
                rank_t k = compute_lis_seq(h_data + qd.offset, qd.n,
                                           h_dp_out + qd.dp_offset);
                if (h_k_per_query) h_k_per_query[q] = k;
            });
        });
    }

    // ---- Phase 3b: GPU batch (blocking) ----
    // If no query went to CPU we can write GPU results directly to the
    // caller's h_dp_out / h_k_per_query — no staging + scatter needed. This
    // is the common fast path on random/reverse batches where the
    // classifier routes nothing to CPU.
    BatchGpuStats gst{};
    auto gpu0 = std::chrono::steady_clock::now();
    const bool use_staging = !sc.cpu_ids.empty();
    if (!sc.gpu_queries.empty()) {
        rank_t* gpu_dp_dst = h_dp_out;
        rank_t* gpu_k_dst  = h_k_per_query;

        if (use_staging) {
            int gpu_dp_extent = 0;
            for (const auto& qd : sc.gpu_queries) {
                int e = qd.dp_offset + qd.n;
                if (e > gpu_dp_extent) gpu_dp_extent = e;
            }
            if (sc.gpu_dp_staging.size() < static_cast<std::size_t>(gpu_dp_extent))
                sc.gpu_dp_staging.resize(gpu_dp_extent);
            if (h_k_per_query &&
                sc.gpu_k_staging.size() < sc.gpu_queries.size())
                sc.gpu_k_staging.resize(sc.gpu_queries.size());
            gpu_dp_dst = sc.gpu_dp_staging.data();
            gpu_k_dst  = h_k_per_query ? sc.gpu_k_staging.data() : nullptr;
        }

        compute_lis_batch_gpu(h_data,
                              sc.gpu_queries.data(),
                              sc.gpu_queries.size(),
                              gpu_dp_dst,
                              gpu_k_dst,
                              opt.gpu,
                              &gst);
    }
    auto gpu1 = std::chrono::steady_clock::now();
    st.ms_gpu    = std::chrono::duration<double, std::milli>(gpu1 - gpu0).count();
    st.gpu_stats = gst;

    // ---- Phase 4: JOIN CPU driver + SCATTER GPU results (only if staging) ----
    if (cpu_driver.joinable()) cpu_driver.join();

    if (use_staging) {
        for (std::size_t i = 0; i < sc.gpu_queries.size(); ++i) {
            const BatchQuery& qd = sc.gpu_queries[i];
            std::copy(sc.gpu_dp_staging.begin() + qd.dp_offset,
                      sc.gpu_dp_staging.begin() + qd.dp_offset + qd.n,
                      h_dp_out + qd.dp_offset);
        }
        if (h_k_per_query) {
            for (std::size_t gi = 0; gi < sc.gpu_orig_q.size(); ++gi) {
                h_k_per_query[sc.gpu_orig_q[gi]] = sc.gpu_k_staging[gi];
            }
        }
    }
    auto cpu1 = std::chrono::steady_clock::now();
    st.ms_cpu = std::chrono::duration<double, std::milli>(cpu1 - cpu0).count();

    auto wall1 = std::chrono::steady_clock::now();
    st.ms_total = std::chrono::duration<double, std::milli>(wall1 - wall0).count();

    if (opt.verbose >= 1) {
        std::fprintf(stderr,
                     "hybrid: ms_total=%.3f  classify=%.3f partition=%.3f cpu=%.3f gpu=%.3f\n"
                     "        gpu internal: h2d=%.3f kernel=%.3f d2h=%.3f\n",
                     st.ms_total, st.ms_classify, ms_partition,
                     st.ms_cpu, st.ms_gpu,
                     gst.ms_h2d, gst.ms_kernel, gst.ms_d2h);
    }
    if (stats) *stats = st;
}

} // namespace lis
