#include "lis_cpu.h"
#include "lis_gpu.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <unistd.h>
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

struct VebResult {
    bool   ok    = false;
    double ms    = 0.0;
    rank_t k     = 0;
};

// Writes input (one integer per line) to a temp file, runs the vEB parallel-LIS
// binary on it, parses "<ans>\t<time_sec>\t..." from its stdout.
static VebResult run_veb(const std::vector<val_t>& input,
                         const std::string& veb_bin, int repeats,
                         const std::string& tmpdir) {
    VebResult r{};
    if (veb_bin.empty()) return r;

    char path[512];
    std::snprintf(path, sizeof(path), "%s/lis_input_%d.txt",
                  tmpdir.c_str(), (int)getpid());
    {
        std::ofstream ofs(path);
        if (!ofs) {
            std::fprintf(stderr, "could not write temp input %s\n", path);
            return r;
        }
        for (val_t v : input) ofs << (long long)v << "\n";
    }

    char cmd[1024];
    std::snprintf(cmd, sizeof(cmd),
                  "%s -i %s -a %zu -r %d 2>/dev/null",
                  veb_bin.c_str(), path, input.size(), repeats);
    FILE* fp = popen(cmd, "r");
    if (!fp) {
        std::fprintf(stderr, "popen failed for veb binary\n");
        std::remove(path);
        return r;
    }
    char buf[1024];
    std::string out;
    while (std::fgets(buf, sizeof(buf), fp)) out += buf;
    int rc = pclose(fp);
    std::remove(path);

    if (rc != 0) {
        std::fprintf(stderr, "veb binary exited %d\n", rc);
        return r;
    }
    // Parallel unweighted output: "<ans>\t<total_time>\t<find_pivot>\t<build_tree>"
    // Time from their `timer::get_total()` is reported in seconds.
    std::istringstream iss(out);
    long long ans = 0;
    double    t   = 0.0;
    if (!(iss >> ans >> t)) {
        std::fprintf(stderr, "unparseable veb output: [%s]\n", out.c_str());
        return r;
    }
    r.ok = true;
    r.k  = (rank_t)ans;
    r.ms = t * 1000.0;
    return r;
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

struct SeqResult {
    bool   ok = false;
    rank_t k  = 0;
    double ms = 0;
};

// Sequential patience-sort baseline. Single-threaded, O(n log n). Same input
// as the GPU and vEB runs. We time `repeats` iterations and report the best.
static SeqResult time_seq(const std::vector<val_t>& input, int repeats) {
    SeqResult r{};
    r.ms = 1e300;
    std::vector<rank_t> dp(input.size());
    for (int i = 0; i < repeats; ++i) {
        auto t0 = std::chrono::high_resolution_clock::now();
        rank_t k = compute_lis_seq(input.data(), input.size(), dp.data());
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (ms < r.ms) { r.ms = ms; r.k = k; r.ok = true; }
    }
    return r;
}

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
        "  --thin N        rolling-window mean-removed threshold (default 256)\n"
        "  --window N      rolling-window size (default 4)\n"
        "  --no-fallback   disable CPU fallback\n"
        "  --verify        verify against sequential\n"
        "  --veb-bin PATH  path to nLogn-LIS/weighted_lis binary for comparison\n"
        "  --tmpdir DIR    where to write temp input files (default /tmp)\n"
        "  --seq           also time sequential patience-sort baseline\n"
        "  -v / -vv        verbose output\n"
        "  --csv           print single-line CSV\n",
        prog);
}

int main(int argc, char** argv) {
    size_t   n          = size_t{1} << 20;
    Pattern  p          = Pattern::Random;
    int      k_target   = 0;
    uint64_t seed       = 42;
    int         repeats    = 3;
    int         verbose    = 0;
    bool        do_verify  = false;
    bool        csv        = false;
    std::string veb_bin;
    std::string tmpdir     = "/tmp";
    bool        do_seq     = false;
    std::string dump_rank_path;
    std::string dump_input_path;
    GpuOptions  opt;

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
        else if (s == "--window" && i + 1 < argc)
            opt.fallback_window = std::atoi(argv[++i]);
        else if (s == "--no-fallback") opt.enable_fallback = false;
        else if (s == "--verify")      do_verify = true;
        else if (s == "-v")            verbose = 1;
        else if (s == "-vv")           verbose = 2;
        else if (s == "--csv")         csv = true;
        else if (s == "--veb-bin" && i + 1 < argc) veb_bin = argv[++i];
        else if (s == "--tmpdir"  && i + 1 < argc) tmpdir  = argv[++i];
        else if (s == "--seq")                     do_seq  = true;
        else if (s == "--dump-rank"  && i + 1 < argc) dump_rank_path  = argv[++i];
        else if (s == "--dump-input" && i + 1 < argc) dump_input_path = argv[++i];
        else if (s == "-h" || s == "--help") { usage(argv[0]); return 0; }
        else { std::fprintf(stderr, "unknown arg: %s\n", s.c_str()); return 1; }
    }
    opt.verbose = verbose;

    auto input = gen_input(n, p, k_target, seed);

    std::vector<rank_t> dp_gpu;
    RunResult           rg = time_gpu(input, opt, repeats, dp_gpu);

    // Run the no-fallback variant whenever it would finish in a reasonable
    // time. The pathological cells are sorted / near-sorted: there k ≈ n,
    // and full-GPU runs n rounds × O(n) per round, taking days at n=1e8+.
    // We skip nofb only when fallback fired AND the LIS length is huge
    // (k > 100K is the empirical threshold where round count × per-round
    // cost makes nofb impractical). Random and bounded-range cells have
    // k < 100K and run cleanly even when fallback fired in the +fb run.
    GpuOptions opt_nofb = opt;
    opt_nofb.enable_fallback = false;
    std::vector<rank_t> dp_gpu_nofb;
    RunResult           rg_nofb{};
    constexpr int       NOFB_K_CAP = 100000;
    bool                ran_nofb =
        !(rg.st_best.n_fallback > 0 && rg.k > NOFB_K_CAP);
    if (ran_nofb) {
        rg_nofb = time_gpu(input, opt_nofb, repeats, dp_gpu_nofb);
    }

    bool ok = true;
    if (do_verify) {
        ok = verify(input, dp_gpu);
        if (ran_nofb) ok = ok && verify(input, dp_gpu_nofb);
    }

    VebResult veb = run_veb(input, veb_bin, repeats, tmpdir);
    bool k_match  = !veb.ok || (veb.k == rg.k);
    if (veb.ok && !k_match) {
        std::fprintf(stderr,
                     "WARN: vEB k=%d does not match GPU k=%d for n=%zu p=%s\n",
                     veb.k, rg.k, n, pname(p));
    }

    // Optional dumps for the W-LIS hybrid (our GPU phase 1 + Gu et al
    // phase 2). dp_gpu_nofb holds the rank for every input position when
    // fallback is disabled — exactly what their `calWeight` consumes.
    if (!dump_rank_path.empty()) {
        FILE* fp = std::fopen(dump_rank_path.c_str(), "wb");
        if (!fp) { std::fprintf(stderr, "could not open %s\n", dump_rank_path.c_str()); return 1; }
        std::fwrite(dp_gpu_nofb.data(), sizeof(rank_t), n, fp);
        std::fclose(fp);
    }
    if (!dump_input_path.empty()) {
        // One value per line, matching the format their `weighted_lis -i`
        // expects, so we can reuse the same input across both pipelines.
        FILE* fp = std::fopen(dump_input_path.c_str(), "w");
        if (!fp) { std::fprintf(stderr, "could not open %s\n", dump_input_path.c_str()); return 1; }
        for (val_t v : input) std::fprintf(fp, "%lld\n", (long long)v);
        std::fclose(fp);
    }

    // Sequential patience-sort baseline (same input as GPU and vEB).
    // Isolates "GPU helps" from "sequential-patience-sort already beats vEB".
    SeqResult seq{};
    if (do_seq) {
        seq = time_seq(input, repeats);
        if (seq.ok && seq.k != rg.k) {
            std::fprintf(stderr,
                         "WARN: seq k=%d does not match GPU k=%d\n",
                         seq.k, rg.k);
        }
    }

    if (csv) {
        // n,pattern,k,ms_gpu,ms_gpu_nofb,ms_veb,ms_seq,sp_vs_veb,sp_vs_seq,
        //   rounds_gpu,n_fb,ms_h2d,ms_fb,verify
        double sp_veb = (veb.ok && rg.ms_best > 0) ? (veb.ms / rg.ms_best) : 0.0;
        double sp_seq = (seq.ok && rg.ms_best > 0) ? (seq.ms / rg.ms_best) : 0.0;
        std::printf(
            "%zu,%s,%d,%.4f,%.4f,%.4f,%.4f,%.3f,%.3f,%d,%zu,%.4f,%.4f,%s\n",
            n, pname(p), rg.k, rg.ms_best,
            ran_nofb ? rg_nofb.ms_best : -1.0,
            veb.ok ? veb.ms : -1.0,
            seq.ok ? seq.ms : -1.0,
            sp_veb, sp_seq,
            rg.st_best.rounds_on_gpu, rg.st_best.n_fallback,
            rg.st_best.ms_h2d, rg.st_best.ms_fallback,
            do_verify ? (ok ? "ok" : "FAIL") : (k_match ? "-" : "k_mismatch"));
        return (ok && k_match) ? 0 : 2;
    }

    std::printf("n=%zu  pattern=%s  k=%d  (seed=%llu)\n", n, pname(p), rg.k,
                (unsigned long long)seed);
    std::printf("  gpu+fb      : %8.3f ms  (h2d=%.3f gpu=%.3f fb=%.3f d2h=%.3f"
                "  rounds_gpu=%d  n_fb=%zu)\n",
                rg.ms_best, rg.st_best.ms_h2d, rg.st_best.ms_gpu,
                rg.st_best.ms_fallback, rg.st_best.ms_d2h,
                rg.st_best.rounds_on_gpu, rg.st_best.n_fallback);
    if (ran_nofb) {
        std::printf("  gpu no-fb   : %8.3f ms  (gpu=%.3f  rounds_gpu=%d)\n",
                    rg_nofb.ms_best, rg_nofb.st_best.ms_gpu,
                    rg_nofb.st_best.rounds_on_gpu);
    } else {
        std::printf("  gpu no-fb   : skipped (fallback triggered — would be O(n^2))\n");
    }
    if (veb.ok)
        std::printf("  veb (cpu)   : %8.3f ms  (k=%d)\n", veb.ms, veb.k);
    if (seq.ok)
        std::printf("  seq (cpu)   : %8.3f ms  (k=%d)\n", seq.ms, seq.k);
    if (veb.ok || seq.ok) {
        std::printf("  speedup     :");
        if (veb.ok) std::printf("  veb/gpu=%.2fx", veb.ms / rg.ms_best);
        if (seq.ok) std::printf("  seq/gpu=%.2fx", seq.ms / rg.ms_best);
        if (veb.ok && seq.ok) std::printf("  seq/veb=%.2fx", seq.ms / veb.ms);
        std::printf("\n");
    }
    if (do_verify)
        std::printf("  verify      : %s\n", ok ? "OK" : "FAIL");
    if (!k_match)
        std::printf("  NOTE        : vEB and GPU disagree on k\n");

    return (ok && k_match) ? 0 : 2;
}
