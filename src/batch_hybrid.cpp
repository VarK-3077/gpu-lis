#include "batch_hybrid.h"
#include "lis_cpu.h"
#include "pool.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <thread>
#include <vector>

namespace lis {

namespace {

// splitmix64: 8-byte state, ~5ns per next(). Replaces mt19937_64 (5KB state,
// 200ns init) which dominated classifier cost at Q=10^5+.
struct Splitmix64 {
    uint64_t s;
    explicit Splitmix64(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
};

// Cheap upfront classifier. Returns sortedness in [0, 1]: fraction of sampled
// (i, j) pairs with i < j and a[i] < a[j]. ~1 for sorted, ~0 for reverse,
// ~0.5 for random. The default sample size of 8 pairs is enough to separate
// random (~0.5 ± 0.18) from sorted (~1.0) at the 0.9 tau threshold while
// keeping per-query work to ~16 cache-cold reads + 8 multiplies.
float sortedness_sample(const val_t* a, int n, int sample_pairs,
                        Splitmix64& rng) {
    if (n < 2) return 0.5f;
    const uint64_t nu = static_cast<uint64_t>(n);
    int ok = 0;
    int s  = 0;
    while (s < sample_pairs) {
        uint64_t r = rng.next();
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
    std::vector<BatchQuery>     gpu_queries;       // remapped (contiguous offsets)
    std::vector<std::size_t>    gpu_orig_q;
    std::vector<val_t>          gpu_data_packed;   // contiguous per-query data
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

    if (!opt.force_gpu) {
        pool->parallel_for(num_queries, [&](std::size_t q) {
            const BatchQuery& qd = h_queries[q];
            if (qd.n < opt.tau_n_min) return;        // keep on GPU
            Splitmix64 rng(0xC0FFEEULL ^ static_cast<uint64_t>(q));
            float s = sortedness_sample(h_data + qd.offset, qd.n,
                                        opt.sample_pairs, rng);
            if (s >= opt.tau_sort) sc.to_cpu[q] = 1;
        });
    }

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

    // When the classifier sends any queries to CPU, the GPU subset will
    // have scattered offsets in h_data and h_dp_out. compute_lis_batch_gpu's
    // chunker assumes contiguous per-chunk regions, so we pack both the
    // input data and (via remapped dp_offsets) the output into dense
    // staging buffers. When cpu_frac == 0, the GPU subset IS the full batch
    // in its original order — we can skip packing and pass the caller's
    // buffers straight through.
    const bool need_packing = !sc.cpu_ids.empty();
    int gpu_data_cursor = 0;
    int gpu_dp_cursor   = 0;
    if (need_packing && !sc.gpu_queries.empty()) {
        for (auto& qd : sc.gpu_queries) {
            qd.offset    = gpu_data_cursor;
            qd.dp_offset = gpu_dp_cursor;
            int padded_n = (qd.n + 3) & ~3;        // 16-byte alignment
            gpu_data_cursor += padded_n;
            gpu_dp_cursor   += qd.n;
        }
        if (sc.gpu_data_packed.size() < static_cast<std::size_t>(gpu_data_cursor))
            sc.gpu_data_packed.resize(gpu_data_cursor);
        pool->parallel_for(sc.gpu_queries.size(), [&](std::size_t i) {
            const BatchQuery& qd_src = h_queries[sc.gpu_orig_q[i]];
            const BatchQuery& qd_dst = sc.gpu_queries[i];
            std::memcpy(sc.gpu_data_packed.data() + qd_dst.offset,
                        h_data + qd_src.offset,
                        qd_src.n * sizeof(val_t));
        });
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

    // ---- Phase 3a: CPU pool fires asynchronously on a helper thread so it
    // runs concurrently with the GPU call. The helper records its own
    // inner wall-clock via `cpu_inner_ms` — that is the actual time the CPU
    // pool spent on patience-sorts, independent of when the main thread
    // got around to joining. When cpu_ids is empty the helper isn't spawned
    // at all and cpu_inner_ms stays 0 (previously it was conflated with the
    // GPU wall, because the bracket ran through the GPU call).
    double       cpu_inner_ms = 0.0;
    std::thread  cpu_driver;
    if (!sc.cpu_ids.empty()) {
        cpu_driver = std::thread([&] {
            auto c0 = std::chrono::steady_clock::now();
            pool->parallel_for(sc.cpu_ids.size(), [&](std::size_t i) {
                std::size_t      q  = sc.cpu_ids[i];
                const BatchQuery& qd = h_queries[q];
                rank_t k = compute_lis_seq(h_data + qd.offset, qd.n,
                                           h_dp_out + qd.dp_offset);
                if (h_k_per_query) h_k_per_query[q] = k;
            });
            auto c1 = std::chrono::steady_clock::now();
            cpu_inner_ms =
                std::chrono::duration<double, std::milli>(c1 - c0).count();
        });
    }

    // ---- Phase 3b: GPU batch (blocking).
    //   Fast path: if gpu_queries is empty, skip the call entirely — no
    //   CUDA setup cost paid. Previously we entered compute_lis_batch_gpu
    //   with num_queries=0 which is a no-op but cheap; safer to bail here.
    //   need_packing decides input/output layout:
    //     false: gpu subset == full batch, original layout. Pass caller's
    //            h_data / h_dp_out through without copies.
    //     true:  gpu subset scattered — use packed data input and packed dp
    //            staging output; scatter results back after GPU done.
    BatchGpuStats gst{};
    double ms_gpu = 0.0;
    if (!sc.gpu_queries.empty()) {
        const val_t* gpu_data_src = need_packing ? sc.gpu_data_packed.data()
                                                 : h_data;
        rank_t*      gpu_dp_dst   = h_dp_out;
        rank_t*      gpu_k_dst    = h_k_per_query;

        if (need_packing) {
            if (sc.gpu_dp_staging.size() < static_cast<std::size_t>(gpu_dp_cursor))
                sc.gpu_dp_staging.resize(gpu_dp_cursor);
            if (h_k_per_query &&
                sc.gpu_k_staging.size() < sc.gpu_queries.size())
                sc.gpu_k_staging.resize(sc.gpu_queries.size());
            gpu_dp_dst = sc.gpu_dp_staging.data();
            gpu_k_dst  = h_k_per_query ? sc.gpu_k_staging.data() : nullptr;
        }

        auto gpu0 = std::chrono::steady_clock::now();
        compute_lis_batch_gpu(gpu_data_src,
                              sc.gpu_queries.data(),
                              sc.gpu_queries.size(),
                              gpu_dp_dst,
                              gpu_k_dst,
                              opt.gpu,
                              &gst);
        auto gpu1 = std::chrono::steady_clock::now();
        ms_gpu = std::chrono::duration<double, std::milli>(gpu1 - gpu0).count();
    }
    st.ms_gpu    = ms_gpu;
    st.gpu_stats = gst;

    // ---- Phase 4: JOIN CPU driver + SCATTER GPU results (if packed) ----
    if (cpu_driver.joinable()) cpu_driver.join();
    st.ms_cpu = cpu_inner_ms;

    if (need_packing) {
        // Scatter each packed-dp slice back to its original position in
        // h_dp_out. Parallelized across pool for large gpu subsets.
        pool->parallel_for(sc.gpu_queries.size(), [&](std::size_t i) {
            const BatchQuery& qd_packed = sc.gpu_queries[i];   // packed offsets
            const BatchQuery& qd_orig   = h_queries[sc.gpu_orig_q[i]];
            std::memcpy(h_dp_out + qd_orig.dp_offset,
                        sc.gpu_dp_staging.data() + qd_packed.dp_offset,
                        qd_orig.n * sizeof(rank_t));
        });
        if (h_k_per_query) {
            for (std::size_t gi = 0; gi < sc.gpu_orig_q.size(); ++gi) {
                h_k_per_query[sc.gpu_orig_q[gi]] = sc.gpu_k_staging[gi];
            }
        }
    }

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
