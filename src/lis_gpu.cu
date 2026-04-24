#include "lis_gpu.cuh"
#include "lis_cpu.h"

#include <cub/cub.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_OK(x)                                                             \
    do {                                                                       \
        cudaError_t _e = (x);                                                  \
        if (_e != cudaSuccess) {                                               \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n",                     \
                         __FILE__, __LINE__, cudaGetErrorString(_e));          \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

namespace lis {
namespace {

// Pack host-provided values into (val, idx) int2 pairs in one pass — also
// subsumes the old iota_kernel.
__global__ void init_pair_kernel(const val_t* __restrict__ input,
                                 int2*        __restrict__ out, size_t n) {
    size_t i      = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (; i < n; i += stride) {
        int2 p;
        p.x    = input[i];
        p.y    = static_cast<int>(i);
        out[i] = p;
    }
}

struct MinFunctor {
    __host__ __device__ __forceinline__ val_t
    operator()(val_t a, val_t b) const { return a < b ? a : b; }
};

// Extracts .x (val) from an int2 — feeds CUB's InclusiveScan over the packed
// (val, idx) pair array so we never materialize a separate value stream.
struct GetVal {
    __host__ __device__ __forceinline__ val_t
    operator()(const int2& p) const { return p.x; }
};

// Flag iterator functor for CUB DeviceSelect. Called once per position by
// the decoupled-lookback select kernel. Returns 1 to keep, 0 to drop.
//
// Side effect: when this element IS a prefix-min (val == pmin), write
// dp[original_index] = round. Fuses what used to be `mark_kernel` into the
// same device kernel that performs compaction — eliminating the kernel
// launch, the keep[] materialization, and the second pass over the array.
struct MarkingFlag {
    const int2*  d_act;
    const val_t* d_pmin;
    rank_t*      d_dp;
    rank_t       round;

    __host__ __device__ __forceinline__ int operator()(int i) const {
#ifdef __CUDA_ARCH__
        int2  p    = d_act[i];
        val_t pm   = d_pmin[i];
        bool  is_r = (p.x == pm);
        if (is_r) d_dp[p.y] = round;
        return is_r ? 0 : 1;
#else
        (void)i; return 0;  // never invoked from host
#endif
    }
};

using ValIter   = thrust::transform_iterator<GetVal, int2*>;
using CountIter = thrust::counting_iterator<int>;
using FlagIter  = thrust::transform_iterator<MarkingFlag, CountIter>;

} // anonymous namespace

rank_t compute_lis_gpu(const val_t* input, size_t n, rank_t* dp_out,
                       const GpuOptions& opt, GpuStats* stats) {
    GpuStats st{};
    if (n == 0) { if (stats) *stats = st; return 0; }
    if (n > static_cast<size_t>(0x7fffffff)) {
        std::fprintf(stderr, "compute_lis_gpu: n=%zu exceeds int32 limit\n", n);
        std::exit(1);
    }

    cudaStream_t stream = 0;

    // Double-buffered packed active array (val in .x, idx in .y). We avoid
    // a separate keep[] buffer — flag is computed on the fly inside CUB's
    // select via a transform iterator. For H2D we stage the user's input
    // through d_pmin (same size val_t[n]) to avoid a 4th n-sized buffer;
    // d_pmin will be overwritten by the first InclusiveScan anyway.
    int2*   d_act     = nullptr;
    int2*   d_tmp     = nullptr;
    val_t*  d_pmin    = nullptr;
    rank_t* d_dp      = nullptr;
    int*    d_nsel    = nullptr;
    // Pinned host int for per-round count readback. With an UNPINNED dst,
    // `cudaMemcpyAsync(&new_active, d_nsel, sizeof(int), DtoH, stream)` falls
    // back to a synchronous transfer inside CUDA (the driver has to bounce
    // through an internal pinned buffer and must fully drain the stream to
    // keep the semantics right). On large k that serialization dominated
    // wall-clock. With a pinned dst it stays async and the per-round sync
    // point collapses to a single cudaStreamSynchronize.
    int*    h_nsel    = nullptr;

    CUDA_OK(cudaMalloc(&d_act,  n * sizeof(int2)));
    CUDA_OK(cudaMalloc(&d_tmp,  n * sizeof(int2)));
    CUDA_OK(cudaMalloc(&d_pmin, n * sizeof(val_t)));
    CUDA_OK(cudaMalloc(&d_dp,   n * sizeof(rank_t)));
    CUDA_OK(cudaMalloc(&d_nsel, sizeof(int)));
    CUDA_OK(cudaMallocHost(&h_nsel, sizeof(int)));
    CUDA_OK(cudaMemsetAsync(d_dp, 0, n * sizeof(rank_t), stream));

    // ---- CUB temp-storage sizing ----
    ValIter   val_iter_sizing(d_act, GetVal{});
    FlagIter  flag_iter_sizing(CountIter(0),
                               MarkingFlag{d_act, d_pmin, d_dp, 0});

    size_t scan_bytes = 0, sel_bytes = 0;
    cub::DeviceScan::InclusiveScan(nullptr, scan_bytes, val_iter_sizing, d_pmin,
                                   MinFunctor(), static_cast<int>(n), stream);
    cub::DeviceSelect::Flagged(nullptr, sel_bytes, d_act, flag_iter_sizing,
                               d_tmp, d_nsel, static_cast<int>(n), stream);
    size_t tmp_bytes = std::max(scan_bytes, sel_bytes);
    void*  d_tmp_cub = nullptr;
    CUDA_OK(cudaMalloc(&d_tmp_cub, tmp_bytes));

    // ---- Timing events ----
    cudaEvent_t ev_start, ev_h2d_done, ev_gpu_done, ev_d2h_done;
    CUDA_OK(cudaEventCreate(&ev_start));
    CUDA_OK(cudaEventCreate(&ev_h2d_done));
    CUDA_OK(cudaEventCreate(&ev_gpu_done));
    CUDA_OK(cudaEventCreate(&ev_d2h_done));
    CUDA_OK(cudaEventRecord(ev_start, stream));

    // ---- H2D + pack into int2 (staging through d_pmin) ----
    CUDA_OK(cudaMemcpyAsync(d_pmin, input, n * sizeof(val_t),
                            cudaMemcpyHostToDevice, stream));
    {
        constexpr int bs = 256;
        int gs = static_cast<int>(std::min<size_t>((n + bs - 1) / bs, 65535));
        init_pair_kernel<<<gs, bs, 0, stream>>>(d_pmin, d_act, n);
    }
    CUDA_OK(cudaEventRecord(ev_h2d_done, stream));

    // ---- Main GPU loop ----
    size_t n_active = n;
    rank_t round    = 0;
    bool   fallback = false;

    const int window_size = opt.fallback_window > 0 ? opt.fallback_window : 0;
    std::vector<int> window(window_size, 0);
    long long        window_sum    = 0;
    int              window_filled = 0, window_wi = 0;

    while (n_active > 0) {
        if (opt.enable_fallback &&
            static_cast<int>(n_active) <= opt.fallback_tau_abs) {
            fallback = true;
            break;
        }
        ++round;
        ++st.rounds_on_gpu;

        // Inclusive prefix-min scan over active values (accessed via
        // TransformInputIterator that reads .x of each packed int2).
        ValIter val_iter(d_act, GetVal{});
        size_t  scan_b = scan_bytes;
        cub::DeviceScan::InclusiveScan(d_tmp_cub, scan_b, val_iter, d_pmin,
                                       MinFunctor(),
                                       static_cast<int>(n_active), stream);

        // Fused mark-and-compact: the flag iterator computes keep AND writes
        // dp[orig_idx] = round for each prefix-min in one side-effectful
        // pass, while CUB's decoupled-lookback select does the compaction.
        // Two kernel launches per round replace four (scan, mark,
        // select_val, select_idx).
        MarkingFlag mf_round{d_act, d_pmin, d_dp, round};
        FlagIter    flag_iter(CountIter(0), mf_round);
        size_t      sel_b = sel_bytes;
        cub::DeviceSelect::Flagged(d_tmp_cub, sel_b, d_act, flag_iter, d_tmp,
                                   d_nsel, static_cast<int>(n_active), stream);

        CUDA_OK(cudaMemcpyAsync(h_nsel, d_nsel, sizeof(int),
                                cudaMemcpyDeviceToHost, stream));
        CUDA_OK(cudaStreamSynchronize(stream));
        int new_active = *h_nsel;

        size_t removed = n_active - static_cast<size_t>(new_active);
        if (opt.verbose >= 2) {
            std::fprintf(stderr, "  r=%d  n_active=%zu  removed=%zu\n",
                         round, n_active, removed);
        }

        std::swap(d_act, d_tmp);
        n_active = static_cast<size_t>(new_active);

        if (window_size > 0) {
            if (window_filled < window_size) {
                ++window_filled;
            } else {
                window_sum -= window[window_wi];
            }
            window[window_wi] = static_cast<int>(removed);
            window_sum       += static_cast<long long>(removed);
            window_wi         = (window_wi + 1) % window_size;

            if (opt.enable_fallback && opt.fallback_tau_thin > 0 &&
                window_filled == window_size) {
                long long mean = window_sum / window_size;
                if (mean < opt.fallback_tau_thin) {
                    fallback = true;
                    break;
                }
            }
        }
    }

    CUDA_OK(cudaEventRecord(ev_gpu_done, stream));

    rank_t k_result = round;

    if (fallback && n_active > 0) {
        // Copy packed active + partial dp to host; unpack and hand the
        // remainder to the CPU patience-sort fallback.
        std::vector<int2>   h_act(n_active);
        std::vector<rank_t> h_dp(n);
        CUDA_OK(cudaMemcpyAsync(h_act.data(), d_act,
                                n_active * sizeof(int2),
                                cudaMemcpyDeviceToHost, stream));
        CUDA_OK(cudaMemcpyAsync(h_dp.data(), d_dp, n * sizeof(rank_t),
                                cudaMemcpyDeviceToHost, stream));
        CUDA_OK(cudaStreamSynchronize(stream));

        std::vector<val_t> h_av(n_active);
        std::vector<idx_t> h_ai(n_active);
        for (size_t i = 0; i < n_active; ++i) {
            h_av[i] = h_act[i].x;
            h_ai[i] = h_act[i].y;
        }

        auto t0 = std::chrono::high_resolution_clock::now();
        rank_t maxr = continue_lis_cpu(h_av.data(), h_ai.data(), n_active,
                                       round + 1, h_dp.data());
        auto t1 = std::chrono::high_resolution_clock::now();
        st.ms_fallback =
            std::chrono::duration<double, std::milli>(t1 - t0).count();
        st.n_fallback = n_active;

        std::copy(h_dp.begin(), h_dp.end(), dp_out);
        k_result = maxr;
        CUDA_OK(cudaEventRecord(ev_d2h_done, stream));
    } else {
        CUDA_OK(cudaMemcpyAsync(dp_out, d_dp, n * sizeof(rank_t),
                                cudaMemcpyDeviceToHost, stream));
        CUDA_OK(cudaEventRecord(ev_d2h_done, stream));
    }

    CUDA_OK(cudaStreamSynchronize(stream));

    float ms_h2d, ms_gpu, ms_d2h, ms_total;
    CUDA_OK(cudaEventElapsedTime(&ms_h2d,   ev_start,    ev_h2d_done));
    CUDA_OK(cudaEventElapsedTime(&ms_gpu,   ev_h2d_done, ev_gpu_done));
    CUDA_OK(cudaEventElapsedTime(&ms_d2h,   ev_gpu_done, ev_d2h_done));
    CUDA_OK(cudaEventElapsedTime(&ms_total, ev_start,    ev_d2h_done));
    st.ms_h2d       = ms_h2d;
    st.ms_gpu       = ms_gpu;
    st.ms_d2h       = ms_d2h;
    st.ms_total     = ms_total;
    st.rounds_total = k_result;

    cudaEventDestroy(ev_start);
    cudaEventDestroy(ev_h2d_done);
    cudaEventDestroy(ev_gpu_done);
    cudaEventDestroy(ev_d2h_done);
    cudaFree(d_act);
    cudaFree(d_tmp);
    cudaFree(d_pmin);
    cudaFree(d_dp);
    cudaFree(d_nsel);
    cudaFreeHost(h_nsel);
    cudaFree(d_tmp_cub);

    if (stats) *stats = st;
    return k_result;
}

} // namespace lis
