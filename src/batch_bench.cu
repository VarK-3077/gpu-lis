#include "batch_gpu.cuh"
#include "batch_hybrid.h"
#include "lis_cpu.h"
#include "pool.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace lis;

// One-shot warm-up so the first timed GPU/hybrid call doesn't eat CUDA
// context init (~500-1000 ms cold) + module loader + driver-side JIT.
// `cudaFree(0)` creates the primary context; a throwaway batch call through
// the real kernel path primes the allocator, pinned-host-register, and
// stream-create overhead too. Run only if any selected config touches the
// GPU; otherwise context init would show up as a bogus delay for CPU-only
// runs. The dummy batch is 1 query of n=64 random, ignored outputs.
static void warmup_gpu() {
    cudaFree(0);
    std::vector<val_t>      ddata(64);
    std::vector<rank_t>     ddp(64, 0);
    std::vector<rank_t>     dk(1, 0);
    std::vector<BatchQuery> dq{ {0, 64, 0} };
    std::mt19937_64 rng(1);
    for (int i = 0; i < 64; ++i) ddata[i] = static_cast<val_t>(i + 1);
    std::shuffle(ddata.begin(), ddata.end(), rng);
    BatchGpuOptions opt;
    opt.chunk_bytes = 0;   // no chunking for single-query warmup
    opt.num_streams = 1;
    compute_lis_batch_gpu(ddata.data(), dq.data(), 1,
                          ddp.data(), dk.data(), opt, nullptr);
}

// ----- Input generation (mirrors bench.cu; duplicated intentionally to keep
//       batch_bench self-contained rather than pulling bench.cu into the lib) -----

enum class Pattern { Random, Reverse, Sorted, NearlySorted, RangeK };

static const char* pname(Pattern p) {
    switch (p) {
        case Pattern::Random:       return "random";
        case Pattern::Reverse:      return "reverse";
        case Pattern::Sorted:       return "sorted";
        case Pattern::NearlySorted: return "near";
        case Pattern::RangeK:       return "range";
    }
    return "?";
}

static void gen_one_query(val_t* out, int n, Pattern p, int k_target,
                          uint64_t seed) {
    std::mt19937_64 rng(seed);
    switch (p) {
        case Pattern::Random: {
            for (int i = 0; i < n; ++i) out[i] = static_cast<val_t>(i + 1);
            std::shuffle(out, out + n, rng);
            break;
        }
        case Pattern::Reverse: {
            for (int i = 0; i < n; ++i) out[i] = static_cast<val_t>(n - i);
            break;
        }
        case Pattern::Sorted: {
            for (int i = 0; i < n; ++i) out[i] = static_cast<val_t>(i + 1);
            break;
        }
        case Pattern::NearlySorted: {
            for (int i = 0; i < n; ++i) out[i] = static_cast<val_t>(i + 1);
            int nswaps = static_cast<int>(std::sqrt((double)n));
            std::uniform_int_distribution<int> uid(0, n - 1);
            for (int s = 0; s < nswaps; ++s) {
                int i = uid(rng), j = uid(rng);
                std::swap(out[i], out[j]);
            }
            break;
        }
        case Pattern::RangeK: {
            int k = k_target > 0 ? k_target
                                 : static_cast<int>(2 * std::sqrt((double)n));
            if (k < 1) k = 1;
            std::uniform_int_distribution<int> uid(1, k);
            for (int i = 0; i < n; ++i) out[i] = static_cast<val_t>(uid(rng));
            break;
        }
    }
}

// Pad segment length up to next multiple of 4 (16 B alignment for vector loads).
static inline int pad4(int n) { return (n + 3) & ~3; }

struct Batch {
    std::vector<val_t>      data;      // concatenated, per-query padded
    std::vector<rank_t>     dp;        // concatenated output
    std::vector<rank_t>     k;         // per-query LIS length
    std::vector<BatchQuery> queries;
};

static Batch build_batch(size_t Q, int n, Pattern p, int k_target,
                         uint64_t base_seed) {
    Batch b;
    const int padded_n = pad4(n);
    b.data.assign(Q * padded_n, 0);
    b.dp.assign(Q * n, 0);        // dp is unpadded; each query's dp is n long
    b.k.assign(Q, 0);
    b.queries.resize(Q);
    for (size_t q = 0; q < Q; ++q) {
        int off    = static_cast<int>(q * padded_n);
        int dp_off = static_cast<int>(q * n);
        b.queries[q] = {off, n, dp_off};
        gen_one_query(b.data.data() + off, n, p, k_target, base_seed ^ q);
        // pad positions [n..padded_n) left as 0 — kernel ignores them via
        // BlockLoad's oob default and per-round `pos < n_active` masking.
    }
    return b;
}

// Mixed-pattern batch. `mix` is a list of (pattern, fraction) pairs whose
// fractions sum to 1.0; this function deterministically assigns each query
// a pattern according to those fractions (round-robin within each fraction
// bucket so the per-batch composition is exact, not statistical). The whole
// point is to exercise the dispatcher on a workload that has BOTH types —
// pure-CPU then suffers on the random portion, pure-GPU suffers on the
// sorted portion, and hybrid gets to win by routing per query.
static Batch build_batch_mixed(size_t Q, int n,
                               const std::vector<std::pair<Pattern,double>>& mix,
                               int k_target, uint64_t base_seed) {
    Batch b;
    const int padded_n = pad4(n);
    b.data.assign(Q * padded_n, 0);
    b.dp.assign(Q * n, 0);
    b.k.assign(Q, 0);
    b.queries.resize(Q);

    // Compute counts per pattern (largest-remainder rounding so the total
    // matches Q exactly).
    std::vector<size_t> counts(mix.size(), 0);
    double frac_sum = 0;
    for (auto& [_, f] : mix) frac_sum += f;
    size_t assigned = 0;
    for (size_t i = 0; i < mix.size(); ++i) {
        counts[i] = static_cast<size_t>(mix[i].second / frac_sum * Q);
        assigned += counts[i];
    }
    // Largest-remainder: top up the deficit on the first bucket.
    if (assigned < Q) counts[0] += (Q - assigned);

    size_t q = 0;
    for (size_t mi = 0; mi < mix.size(); ++mi) {
        Pattern p = mix[mi].first;
        for (size_t cc = 0; cc < counts[mi]; ++cc, ++q) {
            int off    = static_cast<int>(q * padded_n);
            int dp_off = static_cast<int>(q * n);
            b.queries[q] = {off, n, dp_off};
            gen_one_query(b.data.data() + off, n, p, k_target, base_seed ^ q);
        }
    }
    return b;
}

// Per-query random-mix batch. Each query independently samples its
// pattern from `mix` (interpreted as a categorical distribution) — no
// fixed bucket assignment. Closer to how real workloads vary across
// queries: every query has its own independent pattern draw.
static Batch build_batch_random_mix(size_t Q, int n,
                                    const std::vector<std::pair<Pattern,double>>& mix,
                                    int k_target, uint64_t base_seed) {
    Batch b;
    const int padded_n = pad4(n);
    b.data.assign(Q * padded_n, 0);
    b.dp.assign(Q * n, 0);
    b.k.assign(Q, 0);
    b.queries.resize(Q);

    // Build cumulative weights for sampling.
    std::vector<double> cum(mix.size());
    double s = 0;
    for (size_t i = 0; i < mix.size(); ++i) { s += mix[i].second; cum[i] = s; }
    if (s <= 0) { std::fprintf(stderr, "mix has zero total weight\n"); std::exit(1); }

    std::mt19937_64 rng(base_seed ^ 0xCAFEFACEULL);
    for (size_t q = 0; q < Q; ++q) {
        // Roll pattern for this query.
        double r = static_cast<double>(rng() & 0xFFFFFFFFULL) / 4294967296.0 * s;
        Pattern p = mix.back().first;
        for (size_t i = 0; i < mix.size(); ++i) {
            if (r < cum[i]) { p = mix[i].first; break; }
        }
        int off    = static_cast<int>(q * padded_n);
        int dp_off = static_cast<int>(q * n);
        b.queries[q] = {off, n, dp_off};
        gen_one_query(b.data.data() + off, n, p, k_target, base_seed ^ q);
    }
    return b;
}

// Parses "rand:0.5,sorted:0.5" form into a vector of (Pattern, fraction).
// Unrecognised pattern names abort. Fractions don't have to sum to 1; the
// builder normalises.
static std::vector<std::pair<Pattern, double>>
parse_mix_spec(const std::string& spec) {
    std::vector<std::pair<Pattern, double>> out;
    size_t pos = 0;
    while (pos < spec.size()) {
        size_t comma = spec.find(',', pos);
        std::string tok = spec.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        size_t colon = tok.find(':');
        if (colon == std::string::npos) {
            std::fprintf(stderr, "bad mix spec '%s' (need NAME:FRACTION)\n", tok.c_str());
            std::exit(1);
        }
        std::string name = tok.substr(0, colon);
        double frac = std::atof(tok.substr(colon + 1).c_str());
        Pattern p;
        if      (name == "random" || name == "rand") p = Pattern::Random;
        else if (name == "reverse" || name == "rev") p = Pattern::Reverse;
        else if (name == "sorted")                   p = Pattern::Sorted;
        else if (name == "near")                     p = Pattern::NearlySorted;
        else if (name == "range")                    p = Pattern::RangeK;
        else { std::fprintf(stderr, "unknown pattern in mix: %s\n", name.c_str()); std::exit(1); }
        out.push_back({p, frac});
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return out;
}

// Tier-1 verify: full dp compare per query against compute_lis_seq.
static bool verify_tier1(const Batch& b) {
    int mismatches = 0;
    for (size_t q = 0; q < b.queries.size(); ++q) {
        const BatchQuery& qd = b.queries[q];
        std::vector<rank_t> ref(qd.n);
        rank_t k_ref = compute_lis_seq(b.data.data() + qd.offset, qd.n,
                                       ref.data());
        if (k_ref != b.k[q]) {
            if (mismatches < 8)
                std::fprintf(stderr,
                             "  query %zu: k mismatch got=%d ref=%d (n=%d)\n",
                             q, b.k[q], k_ref, qd.n);
            ++mismatches;
            continue;
        }
        for (int i = 0; i < qd.n; ++i) {
            if (b.dp[qd.dp_offset + i] != ref[i]) {
                if (mismatches < 8)
                    std::fprintf(stderr,
                                 "  query %zu i=%d dp mismatch got=%d ref=%d\n",
                                 q, i, b.dp[qd.dp_offset + i], ref[i]);
                ++mismatches;
                break;
            }
        }
    }
    if (mismatches > 0) {
        std::fprintf(stderr, "verify_tier1: %d mismatching queries\n",
                     mismatches);
        return false;
    }
    return true;
}

static void usage(const char* prog) {
    std::printf(
        "Usage: %s [options]\n"
        "  --num-queries Q      default 16\n"
        "  --n N                per-query size, <= 2048 (default 256)\n"
        "  --pattern P          random|reverse|sorted|near|range (default random)\n"
        "  --k K                target k for range pattern\n"
        "  --seed S             default 42\n"
        "  --config C           gpu|cpu|hybrid|veb|all (default gpu)\n"
        "  --threads T          CPU pool size for cpu/hybrid (default 32)\n"
        "  --veb-bin PATH       parallel vEB binary (for config=veb or all)\n"
        "  --tmpdir DIR         temp file dir for vEB shell-out (default /tmp)\n"
        "  --veb-repeats R      vEB -r parameter per query (default 1)\n"
        "  --tau-n-min N        hybrid: min n for CPU dispatch (default 1024)\n"
        "  --tau-sort F         hybrid: min sortedness for CPU dispatch (default 0.90)\n"
        "  --sample-pairs N     hybrid: sortedness sample size (default 32)\n"
        "  --force-gpu          hybrid: skip classifier, all queries -> GPU\n"
        "  --mix \"P1:F1,P2:F2\"  mixed-pattern batch (e.g. \"random:0.5,sorted:0.5\")\n"
        "  --random-mix         draw each query's pattern independently from --mix distribution\n"
        "  --grid-strided       use grid-strided dispatch (default: persistent)\n"
        "  --steal-chunk N      persistent mode steal-batch size (default 8)\n"
        "  --grid-mul N         CTA-per-SM multiplier (default 2)\n"
        "  --chunk-bytes N      device memory budget per chunk (default 1GB, 0=no chunking)\n"
        "  --streams N          number of CUDA streams for pipelining (default 2)\n"
        "  --csv                CSV output (one row per config, no prose)\n"
        "  --csv-header         print header row and exit\n"
        "  --verify             tier-1 full-dp compare against CPU reference\n"
        "  -v                   verbose\n"
        "  -h / --help\n",
        prog);
}

static const char* CSV_HEADER =
    "config,pattern,n,num_queries,total_elements,"
    "ms_total,ms_kernel_or_pool,ms_h2d,ms_d2h,ms_classify,"
    "ms_cpu_side,ms_gpu_side,"
    "qps,ns_per_query,elem_per_sec,"
    "n_cpu_queries,n_gpu_queries,cpu_frac,"
    "tau_n_min,tau_sort,sample_pairs,steal_chunk,tile,grid_mode,"
    "k_mean,k_max,verify_status";

enum class Config { Gpu, Cpu, Hybrid, Veb, All };

struct CpuPoolStats { double ms_total = 0; };

struct VebBatchStats {
    double ms_total           = 0;  // wall-clock over all per-query invocations
    double ms_sum_parsed      = 0;  // sum of the binary's own reported times
    size_t queries_run        = 0;
    size_t k_mismatches       = 0;  // compared against seq reference if requested
};

static VebBatchStats run_veb_batch(const Batch& b,
                                   const std::string& veb_bin,
                                   const std::string& tmpdir,
                                   int veb_repeats,
                                   bool check_k_vs_seq) {
    VebBatchStats s{};
    if (veb_bin.empty()) return s;

    auto t0 = std::chrono::steady_clock::now();
    char path[512];
    std::snprintf(path, sizeof(path), "%s/veb_query_%d.txt",
                  tmpdir.c_str(), (int)getpid());

    for (size_t q = 0; q < b.queries.size(); ++q) {
        const BatchQuery& qd = b.queries[q];

        // Write per-query input
        {
            std::FILE* fp = std::fopen(path, "w");
            if (!fp) {
                std::fprintf(stderr, "veb: failed to write %s\n", path);
                break;
            }
            for (int i = 0; i < qd.n; ++i)
                std::fprintf(fp, "%lld\n",
                             (long long)b.data[qd.offset + i]);
            std::fclose(fp);
        }

        char cmd[1024];
        std::snprintf(cmd, sizeof(cmd),
                      "%s -i %s -a %d -r %d 2>/dev/null",
                      veb_bin.c_str(), path, qd.n, veb_repeats);
        std::FILE* fp = popen(cmd, "r");
        if (!fp) break;
        char buf[1024]; std::string out;
        while (std::fgets(buf, sizeof(buf), fp)) out += buf;
        int rc = pclose(fp);
        if (rc != 0) {
            std::fprintf(stderr, "veb: binary exited %d on query %zu\n",
                         rc, q);
            break;
        }

        long long k_veb = 0;
        double    t_sec = 0.0;
        {
            std::istringstream iss(out);
            iss >> k_veb >> t_sec;
        }
        s.ms_sum_parsed += t_sec * 1000.0;
        ++s.queries_run;

        if (check_k_vs_seq) {
            // Recompute k via CPU reference to cross-check
            std::vector<rank_t> tmp(qd.n);
            rank_t kref = compute_lis_seq(b.data.data() + qd.offset, qd.n,
                                           tmp.data());
            if (static_cast<rank_t>(k_veb) != kref) ++s.k_mismatches;
        }
    }
    std::remove(path);
    auto t1 = std::chrono::steady_clock::now();
    s.ms_total = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return s;
}

// Persistent thread pool owned by main. First call constructs it;
// subsequent calls reuse the same workers (no per-call std::thread spawn).
static lis::PersistentPool* get_cpu_pool(int T) {
    static std::unique_ptr<lis::PersistentPool> pool;
    static int pool_T = 0;
    if (!pool || pool_T != T) {
        pool.reset();
        pool = std::unique_ptr<lis::PersistentPool>(
            new lis::PersistentPool(T));
        pool_T = T;
    }
    return pool.get();
}

static CpuPoolStats run_cpu_pool(const Batch& b, int T,
                                 std::vector<rank_t>& dp_out,
                                 std::vector<rank_t>& k_out) {
    CpuPoolStats s{};
    dp_out.assign(b.dp.size(), 0);
    k_out.assign(b.k.size(), 0);

    auto* pool = get_cpu_pool(T);
    auto t0 = std::chrono::steady_clock::now();
    pool->parallel_for(b.queries.size(), [&](std::size_t i) {
        const BatchQuery& qd = b.queries[i];
        rank_t kq = compute_lis_seq(b.data.data() + qd.offset, qd.n,
                                    dp_out.data() + qd.dp_offset);
        k_out[i] = kq;
    });
    auto t1 = std::chrono::steady_clock::now();
    s.ms_total = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return s;
}

int main(int argc, char** argv) {
    size_t   Q         = 16;
    int      n         = 256;
    Pattern  p         = Pattern::Random;
    int      k_target  = 0;
    uint64_t seed      = 42;
    bool     do_verify = false;
    int      verbose   = 0;
    bool     csv       = false;
    Config   cfg       = Config::Gpu;
    int      threads   = 32;
    std::string veb_bin;
    std::string tmpdir = "/tmp";
    int      veb_repeats = 1;
    BatchGpuOptions    gpu_opt;
    BatchHybridOptions hy_opt;  // defaults per batch_hybrid.h
    std::string mix_spec;       // when set, queries follow this mix instead of single `p`
    bool        random_mix = false;  // per-query independent draw vs fixed bucket counts

    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        if (s == "--num-queries" && i + 1 < argc)
            Q = std::strtoull(argv[++i], nullptr, 10);
        else if (s == "--n" && i + 1 < argc)
            n = std::atoi(argv[++i]);
        else if (s == "--pattern" && i + 1 < argc) {
            std::string x = argv[++i];
            if      (x == "random")  p = Pattern::Random;
            else if (x == "reverse") p = Pattern::Reverse;
            else if (x == "sorted")  p = Pattern::Sorted;
            else if (x == "near")    p = Pattern::NearlySorted;
            else if (x == "range")   p = Pattern::RangeK;
            else { std::fprintf(stderr, "bad pattern %s\n", x.c_str()); return 1; }
        }
        else if (s == "--k"            && i + 1 < argc) k_target = std::atoi(argv[++i]);
        else if (s == "--seed"         && i + 1 < argc) seed = std::strtoull(argv[++i], nullptr, 10);
        else if (s == "--config"       && i + 1 < argc) {
            std::string x = argv[++i];
            if      (x == "gpu")    cfg = Config::Gpu;
            else if (x == "cpu")    cfg = Config::Cpu;
            else if (x == "hybrid") cfg = Config::Hybrid;
            else if (x == "veb")    cfg = Config::Veb;
            else if (x == "all")    cfg = Config::All;
            else { std::fprintf(stderr, "bad config %s\n", x.c_str()); return 1; }
        }
        else if (s == "--threads"      && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (s == "--veb-bin"      && i + 1 < argc) veb_bin = argv[++i];
        else if (s == "--tmpdir"       && i + 1 < argc) tmpdir  = argv[++i];
        else if (s == "--veb-repeats"  && i + 1 < argc) veb_repeats = std::atoi(argv[++i]);
        else if (s == "--tau-n-min"    && i + 1 < argc) hy_opt.tau_n_min  = std::atoi(argv[++i]);
        else if (s == "--tau-sort"     && i + 1 < argc) hy_opt.tau_sort   = std::atof(argv[++i]);
        else if (s == "--sample-pairs" && i + 1 < argc) hy_opt.sample_pairs = std::atoi(argv[++i]);
        else if (s == "--force-gpu")                    hy_opt.force_gpu = true;
        else if (s == "--mix" && i + 1 < argc)          mix_spec = argv[++i];
        else if (s == "--random-mix")                   random_mix = true;
        else if (s == "--grid-strided")                 gpu_opt.use_grid_strided = true;
        else if (s == "--steal-chunk"  && i + 1 < argc) gpu_opt.steal_chunk     = std::atoi(argv[++i]);
        else if (s == "--grid-mul"     && i + 1 < argc) gpu_opt.grid_multiplier = std::atoi(argv[++i]);
        else if (s == "--chunk-bytes"  && i + 1 < argc) gpu_opt.chunk_bytes = std::strtoull(argv[++i], nullptr, 10);
        else if (s == "--streams"      && i + 1 < argc) gpu_opt.num_streams = std::atoi(argv[++i]);
        else if (s == "--verify")                       do_verify = true;
        else if (s == "--csv")                          csv = true;
        else if (s == "--csv-header") { std::printf("%s\n", CSV_HEADER); return 0; }
        else if (s == "-v")                             verbose = 1;
        else if (s == "-h" || s == "--help") { usage(argv[0]); return 0; }
        else { std::fprintf(stderr, "unknown: %s\n", s.c_str()); return 1; }
    }
    gpu_opt.verbose        = verbose;
    hy_opt.verbose         = verbose;
    hy_opt.gpu             = gpu_opt;
    hy_opt.num_cpu_threads = threads;

    if (n > 2048) {
        std::fprintf(stderr,
                     "Phase 1 supports n <= 2048 (SMALL + MEDIUM kernels). "
                     "Got n=%d.\n", n);
        return 1;
    }

    // Warm up CUDA if any selected config will touch the GPU. Must run
    // before we build the batch (so batch build overlaps nothing) and
    // definitely before the first timed config block.
    const bool touches_gpu =
        (cfg == Config::Gpu || cfg == Config::Hybrid || cfg == Config::All);
    if (touches_gpu) warmup_gpu();

    Batch b;
    if (!mix_spec.empty()) {
        auto mix = parse_mix_spec(mix_spec);
        b = random_mix
              ? build_batch_random_mix(Q, n, mix, k_target, seed)
              : build_batch_mixed(Q, n, mix, k_target, seed);
    } else {
        b = build_batch(Q, n, p, k_target, seed);
    }

    auto print_line = [&](const char* label, double ms_total, double qps) {
        std::printf("  %-10s: ms_total=%8.3f   qps=%10.2f\n",
                    label, ms_total, qps);
    };

    auto k_stats = [&](const std::vector<rank_t>& k_vec,
                       double& k_mean, rank_t& k_max) {
        k_mean = 0; k_max = 0;
        for (rank_t v : k_vec) {
            k_mean += v;
            if (v > k_max) k_max = v;
        }
        if (!k_vec.empty()) k_mean /= k_vec.size();
    };

    struct Row {
        const char* cfg;
        double ms_total, ms_kernel_or_pool, ms_h2d, ms_d2h, ms_classify;
        double ms_cpu_side, ms_gpu_side;
        size_t n_cpu, n_gpu;
        double cpu_frac;
        int    tile;
        const char* grid_mode;
        double k_mean;
        rank_t k_max;
        const char* verify_status;
    };
    auto emit_csv = [&](const Row& r) {
        long long total_elems = (long long)Q * n;
        double    qps = r.ms_total > 0 ? 1000.0 * Q / r.ms_total : 0.0;
        double    nspq = r.ms_total > 0 ? 1e6 * r.ms_total / Q : 0.0;
        double    eps = r.ms_total > 0 ? 1000.0 * total_elems / r.ms_total : 0.0;
        std::printf(
            "%s,%s,%d,%zu,%lld,"
            "%.4f,%.4f,%.4f,%.4f,%.4f,"
            "%.4f,%.4f,"
            "%.2f,%.2f,%.2f,"
            "%zu,%zu,%.4f,"
            "%d,%.4f,%d,%d,%d,%s,"
            "%.2f,%d,%s\n",
            r.cfg, pname(p), n, Q, total_elems,
            r.ms_total, r.ms_kernel_or_pool, r.ms_h2d, r.ms_d2h, r.ms_classify,
            r.ms_cpu_side, r.ms_gpu_side,
            qps, nspq, eps,
            r.n_cpu, r.n_gpu, r.cpu_frac,
            hy_opt.tau_n_min, hy_opt.tau_sort, hy_opt.sample_pairs,
            gpu_opt.steal_chunk, r.tile, r.grid_mode,
            r.k_mean, r.k_max, r.verify_status);
    };

    if (!csv) {
        std::printf("batch: Q=%zu n=%d pattern=%s  (seed=%llu)\n",
                    Q, n, pname(p), (unsigned long long)seed);
    }

    bool any_fail = false;

    auto verify_status = [&](bool ok) -> const char* {
        return do_verify ? (ok ? "ok" : "FAIL") : "-";
    };

    if (cfg == Config::Gpu || cfg == Config::All) {
        // Fresh output buffers; reuse input/queries from `b` (no copy).
        std::vector<rank_t> dp_gpu(b.dp.size(), 0);
        std::vector<rank_t> k_gpu(b.k.size(),  0);
        BatchGpuStats stats{};
        // Wall-clock for apples-to-apples with hybrid (hybrid also uses
        // wall-clock). compute_lis_batch_gpu's internal ms_total is CUDA-
        // event-only and excludes cudaMalloc/free, H2D staging, etc.
        auto t0 = std::chrono::steady_clock::now();
        compute_lis_batch_gpu(b.data.data(), b.queries.data(),
                              b.queries.size(), dp_gpu.data(), k_gpu.data(),
                              gpu_opt, &stats);
        auto t1 = std::chrono::steady_clock::now();
        double ms_wall =
            std::chrono::duration<double, std::milli>(t1 - t0).count();
        bool ok = true;
        if (do_verify) {
            Batch tmp = b; tmp.dp = dp_gpu; tmp.k = k_gpu;
            ok = verify_tier1(tmp);
            any_fail |= !ok;
        }
        double kmean; rank_t kmax; k_stats(k_gpu, kmean, kmax);
        const char* label = gpu_opt.use_grid_strided ? "gpu-grid" : "gpu-pers";
        const char* mode  = gpu_opt.use_grid_strided ? "grid-strided" : "persistent";
        if (csv) {
            Row r{ label, ms_wall, stats.ms_kernel, stats.ms_h2d,
                   stats.ms_d2h, 0.0, 0.0, 0.0, 0, Q, 0.0,
                   stats.tile, mode, kmean, kmax, verify_status(ok) };
            emit_csv(r);
        } else {
            double qps = ms_wall > 0 ? 1000.0 * Q / ms_wall : 0;
            print_line(label, ms_wall, qps);
            std::printf("               h2d=%.3f kernel=%.3f d2h=%.3f"
                        " event_total=%.3f  ctas=%d tile=%d\n",
                        stats.ms_h2d, stats.ms_kernel, stats.ms_d2h,
                        stats.ms_total, stats.num_ctas, stats.tile);
            if (do_verify) std::printf("    verify: %s\n", ok ? "OK" : "FAIL");
        }
    }

    if (cfg == Config::Cpu || cfg == Config::All) {
        Batch bc = b;
        std::vector<rank_t> dp_cpu, k_cpu;
        auto s = run_cpu_pool(bc, threads, dp_cpu, k_cpu);
        bool ok = true;
        if (do_verify) {
            Batch tmp = b; tmp.dp = dp_cpu; tmp.k = k_cpu;
            ok = verify_tier1(tmp);
            any_fail |= !ok;
        }
        double kmean; rank_t kmax; k_stats(k_cpu, kmean, kmax);
        if (csv) {
            Row r{ "cpu-pool", s.ms_total, s.ms_total, 0.0, 0.0, 0.0,
                   s.ms_total, 0.0, Q, 0, 1.0,
                   0, "-", kmean, kmax, verify_status(ok) };
            emit_csv(r);
        } else {
            double qps = s.ms_total > 0 ? 1000.0 * Q / s.ms_total : 0;
            print_line("cpu-pool", s.ms_total, qps);
            std::printf("               threads=%d\n", threads);
            if (do_verify) std::printf("    verify: %s\n", ok ? "OK" : "FAIL");
        }
    }

    if (cfg == Config::Veb || cfg == Config::All) {
        if (veb_bin.empty()) {
            if (!csv)
                std::fprintf(stderr,
                             "  veb       : skipped — pass --veb-bin PATH\n");
        } else {
            auto s = run_veb_batch(b, veb_bin, tmpdir, veb_repeats, do_verify);
            bool ok = (s.k_mismatches == 0);
            if (do_verify) any_fail |= !ok;
            if (csv) {
                Row r{ "cpu-veb", s.ms_total, s.ms_sum_parsed,
                       0.0, 0.0, 0.0, s.ms_total, 0.0,
                       Q, 0, 1.0, 0, "-", 0.0, 0,
                       verify_status(ok) };
                emit_csv(r);
            } else {
                double qps = s.ms_total > 0 ? 1000.0 * Q / s.ms_total : 0;
                print_line("veb", s.ms_total, qps);
                std::printf("               parsed_sum=%.3f  queries_run=%zu "
                            " k_mismatches=%zu\n",
                            s.ms_sum_parsed, s.queries_run, s.k_mismatches);
            }
        }
    }

    if (cfg == Config::Hybrid || cfg == Config::All) {
        Batch bh = b;
        bh.dp.assign(b.dp.size(), 0);
        bh.k.assign(b.k.size(), 0);
        BatchHybridStats stats{};
        run_batch_hybrid(bh.data.data(), bh.queries.data(),
                         bh.queries.size(), bh.dp.data(), bh.k.data(),
                         hy_opt, &stats);
        bool ok = true;
        if (do_verify) {
            Batch tmp = b; tmp.dp = bh.dp; tmp.k = bh.k;
            ok = verify_tier1(tmp);
            any_fail |= !ok;
        }
        double kmean; rank_t kmax; k_stats(bh.k, kmean, kmax);
        const char* mode = gpu_opt.use_grid_strided ? "grid-strided" : "persistent";
        if (csv) {
            Row r{ "hybrid", stats.ms_total, stats.gpu_stats.ms_kernel,
                   stats.gpu_stats.ms_h2d, stats.gpu_stats.ms_d2h,
                   stats.ms_classify,
                   stats.ms_cpu, stats.ms_gpu,
                   stats.n_cpu_queries, stats.n_gpu_queries, stats.cpu_frac,
                   stats.gpu_stats.tile, mode, kmean, kmax,
                   verify_status(ok) };
            emit_csv(r);
        } else {
            double qps = stats.ms_total > 0 ? 1000.0 * Q / stats.ms_total : 0;
            print_line("hybrid", stats.ms_total, qps);
            std::printf("               cpu=%.3f  gpu=%.3f  classify=%.3f"
                        "  cpu_frac=%.3f  (n_cpu=%zu n_gpu=%zu)\n",
                        stats.ms_cpu, stats.ms_gpu, stats.ms_classify,
                        stats.cpu_frac, stats.n_cpu_queries, stats.n_gpu_queries);
            if (do_verify) std::printf("    verify: %s\n", ok ? "OK" : "FAIL");
        }
    }

    return any_fail ? 2 : 0;
}
