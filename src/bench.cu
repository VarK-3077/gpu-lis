#include "lis_cpu.h"
#include "lis_gpu.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace lis;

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

static std::vector<val_t> gen_input(size_t n, Pattern p, int k_target,
                                    uint64_t seed) {
    std::vector<val_t> a(n);
    std::mt19937_64 rng(seed);
    switch (p) {
        case Pattern::Random: {
            for (size_t i = 0; i < n; ++i) a[i] = static_cast<val_t>(i + 1);
            std::shuffle(a.begin(), a.end(), rng);
            break;
        }
        case Pattern::Reverse: {
            for (size_t i = 0; i < n; ++i)
                a[i] = static_cast<val_t>(n - i);
            break;
        }
        case Pattern::Sorted: {
            for (size_t i = 0; i < n; ++i) a[i] = static_cast<val_t>(i + 1);
            break;
        }
        case Pattern::NearlySorted: {
            for (size_t i = 0; i < n; ++i) a[i] = static_cast<val_t>(i + 1);
            size_t nswaps = static_cast<size_t>(std::sqrt((double)n));
            std::uniform_int_distribution<size_t> uid(0, n - 1);
            for (size_t s = 0; s < nswaps; ++s) {
                size_t i = uid(rng), j = uid(rng);
                std::swap(a[i], a[j]);
            }
            break;
        }
        case Pattern::RangeK: {
            int k = k_target > 0 ? k_target
                                 : static_cast<int>(2 * std::sqrt((double)n));
            if (k < 1) k = 1;
            std::uniform_int_distribution<int> uid(1, k);
            for (size_t i = 0; i < n; ++i)
                a[i] = static_cast<val_t>(uid(rng));
            break;
        }
    }
    return a;
}

static bool verify(const std::vector<val_t>&  input,
                   const std::vector<rank_t>& dp_got) {
    std::vector<rank_t> ref(input.size());
    compute_lis_seq(input.data(), input.size(), ref.data());
    for (size_t i = 0; i < input.size(); ++i) {
        if (ref[i] != dp_got[i]) {
            std::fprintf(stderr,
                         "verify FAIL at i=%zu: got=%d ref=%d (input=%d)\n",
                         i, dp_got[i], ref[i], input[i]);
            return false;
        }
    }
    return true;
}

struct RunResult {
    rank_t k;
    double ms_best;
    GpuStats st_best;
};

static RunResult time_gpu(const std::vector<val_t>& input,
                          const GpuOptions& opt, int repeats,
                          std::vector<rank_t>& dp_out) {
    RunResult r{};
    r.ms_best = 1e300;
    dp_out.assign(input.size(), 0);
    for (int i = 0; i < repeats; ++i) {
        GpuStats st;
        std::vector<rank_t> tmp(input.size());
        rank_t k = compute_lis_gpu(input.data(), input.size(), tmp.data(),
                                   opt, &st);
        if (st.ms_total < r.ms_best) {
            r.ms_best = st.ms_total;
            r.st_best = st;
            r.k       = k;
            dp_out.swap(tmp);
        }
    }
    return r;
}

static double time_seq(const std::vector<val_t>& input, int repeats,
                       std::vector<rank_t>& dp_out, rank_t& k_out) {
    dp_out.assign(input.size(), 0);
    double best = 1e300;
    for (int i = 0; i < repeats; ++i) {
        std::vector<rank_t> tmp(input.size());
        auto t0 = std::chrono::high_resolution_clock::now();
        rank_t k = compute_lis_seq(input.data(), input.size(), tmp.data());
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (ms < best) {
            best  = ms;
            k_out = k;
            dp_out.swap(tmp);
        }
    }
    return best;
}

static void usage(const char* prog) {
    std::printf(
        "Usage: %s [options]\n"
        "  -n N            input size (default 1<<20)\n"
        "  -p PATTERN      random|reverse|sorted|near|range  (default "
        "random)\n"
        "  -k K            target LIS length (for pattern=range)\n"
        "  -s SEED         RNG seed (default 42)\n"
        "  -r REPS         repetitions, best time reported (default 3)\n"
        "  --tau N         absolute fallback threshold (default 4096)\n"
        "  --thin N        thin-round fallback threshold (default 0 = off)\n"
        "  --no-fallback   disable CPU fallback\n"
        "  --verify        verify against sequential\n"
        "  -v / -vv        verbose output\n"
        "  --csv           print single-line CSV\n",
        prog);
}

int main(int argc, char** argv) {
    size_t   n          = size_t{1} << 20;
    Pattern  p          = Pattern::Random;
    int      k_target   = 0;
    uint64_t seed       = 42;
    int      repeats    = 3;
    int      verbose    = 0;
    bool     do_verify  = false;
    bool     csv        = false;
    GpuOptions opt;

    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        if (s == "-n" && i + 1 < argc)
            n = std::strtoull(argv[++i], nullptr, 10);
        else if (s == "-p" && i + 1 < argc) {
            std::string x = argv[++i];
            if (x == "random")       p = Pattern::Random;
            else if (x == "reverse") p = Pattern::Reverse;
            else if (x == "sorted")  p = Pattern::Sorted;
            else if (x == "near")    p = Pattern::NearlySorted;
            else if (x == "range")   p = Pattern::RangeK;
            else { std::fprintf(stderr, "bad -p %s\n", x.c_str()); return 1; }
        } else if (s == "-k" && i + 1 < argc)
            k_target = std::atoi(argv[++i]);
        else if (s == "-s" && i + 1 < argc)
            seed = std::strtoull(argv[++i], nullptr, 10);
        else if (s == "-r" && i + 1 < argc)
            repeats = std::atoi(argv[++i]);
        else if (s == "--tau" && i + 1 < argc)
            opt.fallback_tau_abs = std::atoi(argv[++i]);
        else if (s == "--thin" && i + 1 < argc)
            opt.fallback_tau_thin = std::atoi(argv[++i]);
        else if (s == "--no-fallback") opt.enable_fallback = false;
        else if (s == "--verify")      do_verify = true;
        else if (s == "-v")            verbose = 1;
        else if (s == "-vv")           verbose = 2;
        else if (s == "--csv")         csv = true;
        else if (s == "-h" || s == "--help") { usage(argv[0]); return 0; }
        else { std::fprintf(stderr, "unknown arg: %s\n", s.c_str()); return 1; }
    }
    opt.verbose = verbose;

    auto input = gen_input(n, p, k_target, seed);

    std::vector<rank_t> dp_seq;
    rank_t              k_seq = 0;
    double ms_seq = time_seq(input, repeats, dp_seq, k_seq);

    std::vector<rank_t> dp_gpu;
    RunResult           rg = time_gpu(input, opt, repeats, dp_gpu);

    GpuOptions opt_nofb = opt;
    opt_nofb.enable_fallback = false;
    std::vector<rank_t> dp_gpu_nofb;
    RunResult           rg_nofb = time_gpu(input, opt_nofb, repeats, dp_gpu_nofb);

    bool ok = true;
    if (do_verify) ok = verify(input, dp_gpu) && verify(input, dp_gpu_nofb);

    if (csv) {
        // n,pattern,k,ms_seq,ms_gpu,ms_gpu_nofb,speedup_vs_seq,rounds_gpu,n_fallback,ms_h2d,ms_fallback,verify
        std::printf(
            "%zu,%s,%d,%.4f,%.4f,%.4f,%.3f,%d,%zu,%.4f,%.4f,%s\n",
            n, pname(p), rg.k, ms_seq, rg.ms_best, rg_nofb.ms_best,
            ms_seq / rg.ms_best, rg.st_best.rounds_on_gpu,
            rg.st_best.n_fallback, rg.st_best.ms_h2d, rg.st_best.ms_fallback,
            do_verify ? (ok ? "ok" : "FAIL") : "-");
        return ok ? 0 : 2;
    }

    std::printf("n=%zu  pattern=%s  k=%d  (seed=%llu)\n", n, pname(p), rg.k,
                (unsigned long long)seed);
    std::printf("  seq         : %8.3f ms\n", ms_seq);
    std::printf("  gpu+fb      : %8.3f ms  (h2d=%.3f gpu=%.3f fb=%.3f d2h=%.3f"
                "  rounds_gpu=%d  n_fb=%zu)\n",
                rg.ms_best, rg.st_best.ms_h2d, rg.st_best.ms_gpu,
                rg.st_best.ms_fallback, rg.st_best.ms_d2h,
                rg.st_best.rounds_on_gpu, rg.st_best.n_fallback);
    std::printf("  gpu no-fb   : %8.3f ms  (gpu=%.3f  rounds_gpu=%d)\n",
                rg_nofb.ms_best, rg_nofb.st_best.ms_gpu,
                rg_nofb.st_best.rounds_on_gpu);
    std::printf("  speedup     : %.2fx (gpu+fb)   %.2fx (gpu no-fb)\n",
                ms_seq / rg.ms_best, ms_seq / rg_nofb.ms_best);
    if (do_verify)
        std::printf("  verify      : %s\n", ok ? "OK" : "FAIL");

    return ok ? 0 : 2;
}
