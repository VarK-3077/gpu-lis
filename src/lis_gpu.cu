#include "lis_gpu.cuh"
#include "lis_cpu.h"

#include <cub/cub.cuh>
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

// Fill out[i] = i for i in [0, n).
__global__ void iota_kernel(idx_t* __restrict__ out, size_t n) {
    size_t i      = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (; i < n; i += stride) out[i] = static_cast<idx_t>(i);
}

// For each active slot i: mark it as belonging to this round iff its value
// equals the inclusive prefix-min up to i. Write dp[orig_idx[i]] = round on
// selected elements; set keep[i] = 0 for selected, 1 for survivors (so that
// DeviceSelect with d_keep as flags retains survivors).
__global__ void mark_kernel(const val_t*   __restrict__ act_val,
                            const idx_t*   __restrict__ act_idx,
                            const val_t*   __restrict__ pmin,
                            rank_t*        __restrict__ dp,
                            std::uint8_t*  __restrict__ keep,
                            rank_t round,
                            size_t n) {
    size_t i      = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (; i < n; i += stride) {
        val_t v     = act_val[i];
        val_t m     = pmin[i];
        bool  is_r  = (v == m);
        if (is_r) dp[act_idx[i]] = round;
        keep[i] = is_r ? static_cast<std::uint8_t>(0)
                       : static_cast<std::uint8_t>(1);
    }
}

struct MinFunctor {
    __host__ __device__ __forceinline__ val_t operator()(val_t a, val_t b) const {
        return a < b ? a : b;
    }
};

} // anonymous namespace

rank_t compute_lis_gpu(const val_t* input, size_t n, rank_t* dp_out,
                       const GpuOptions& opt, GpuStats* stats) {
    GpuStats st{};
    if (n == 0) {
        if (stats) *stats = st;
        return 0;
    }
    if (n > static_cast<size_t>(0x7fffffff)) {
        std::fprintf(stderr, "compute_lis_gpu: n=%zu exceeds int32 limit\n", n);
        std::exit(1);
    }

    cudaStream_t stream = 0;

    // Device buffers: double-buffered active (val,idx) pair, scan output,
    // keep flag, output dp array, selected count.
    val_t*        d_act_val = nullptr;
    val_t*        d_tmp_val = nullptr;
    val_t*        d_pmin    = nullptr;
    idx_t*        d_act_idx = nullptr;
    idx_t*        d_tmp_idx = nullptr;
    std::uint8_t* d_keep    = nullptr;
    rank_t*       d_dp      = nullptr;
    int*          d_nsel    = nullptr;

    CUDA_OK(cudaMalloc(&d_act_val, n * sizeof(val_t)));
    CUDA_OK(cudaMalloc(&d_tmp_val, n * sizeof(val_t)));
    CUDA_OK(cudaMalloc(&d_pmin,    n * sizeof(val_t)));
    CUDA_OK(cudaMalloc(&d_act_idx, n * sizeof(idx_t)));
    CUDA_OK(cudaMalloc(&d_tmp_idx, n * sizeof(idx_t)));
    CUDA_OK(cudaMalloc(&d_keep,    n * sizeof(std::uint8_t)));
    CUDA_OK(cudaMalloc(&d_dp,      n * sizeof(rank_t)));
    CUDA_OK(cudaMalloc(&d_nsel,    sizeof(int)));
    CUDA_OK(cudaMemsetAsync(d_dp, 0, n * sizeof(rank_t), stream));

    // CUB temp-storage sizing (worst case at initial n).
    size_t scan_bytes = 0, sel_bytes = 0;
    cub::DeviceScan::InclusiveScan(nullptr, scan_bytes, d_act_val, d_pmin,
                                   MinFunctor(), static_cast<int>(n), stream);
    cub::DeviceSelect::Flagged(nullptr, sel_bytes, d_act_val, d_keep,
                               d_tmp_val, d_nsel, static_cast<int>(n), stream);
    size_t tmp_bytes = std::max(scan_bytes, sel_bytes);
    void*  d_tmp_cub = nullptr;
    CUDA_OK(cudaMalloc(&d_tmp_cub, tmp_bytes));

    // Events for timing.
    cudaEvent_t ev_start, ev_h2d_done, ev_gpu_done, ev_d2h_done;
    CUDA_OK(cudaEventCreate(&ev_start));
    CUDA_OK(cudaEventCreate(&ev_h2d_done));
    CUDA_OK(cudaEventCreate(&ev_gpu_done));
    CUDA_OK(cudaEventCreate(&ev_d2h_done));

    CUDA_OK(cudaEventRecord(ev_start, stream));

    // Upload input, initialize indices.
    CUDA_OK(cudaMemcpyAsync(d_act_val, input, n * sizeof(val_t),
                            cudaMemcpyHostToDevice, stream));
    {
        constexpr int bs = 256;
        int gs = static_cast<int>(std::min<size_t>((n + bs - 1) / bs, 65535));
        iota_kernel<<<gs, bs, 0, stream>>>(d_act_idx, n);
    }
    CUDA_OK(cudaEventRecord(ev_h2d_done, stream));

    // Main GPU loop.
    size_t n_active = n;
    rank_t round    = 0;
    bool   fallback = false;

    // Rolling window of the last W rounds' removed-element counts (`m_r`).
    // We fall back once the window is full AND its mean drops below
    // `fallback_tau_thin`. Single-round noise (one tiny round followed by a
    // big one) does not trigger.
    const int window_size = opt.fallback_window > 0 ? opt.fallback_window : 0;
    std::vector<int> window(window_size, 0);
    long long        window_sum      = 0;
    int              window_filled   = 0;
    int              window_wi       = 0;

    while (n_active > 0) {
        if (opt.enable_fallback &&
            static_cast<int>(n_active) <= opt.fallback_tau_abs) {
            fallback = true;
            break;
        }

        ++round;
        ++st.rounds_on_gpu;

        size_t scan_b = scan_bytes;
        cub::DeviceScan::InclusiveScan(d_tmp_cub, scan_b, d_act_val, d_pmin,
                                       MinFunctor(),
                                       static_cast<int>(n_active), stream);

        {
            constexpr int bs = 256;
            int gs = static_cast<int>(
                std::min<size_t>((n_active + bs - 1) / bs, 65535));
            mark_kernel<<<gs, bs, 0, stream>>>(d_act_val, d_act_idx, d_pmin,
                                               d_dp, d_keep, round, n_active);
        }

        size_t sel_b = sel_bytes;
        cub::DeviceSelect::Flagged(d_tmp_cub, sel_b, d_act_val, d_keep,
                                   d_tmp_val, d_nsel,
                                   static_cast<int>(n_active), stream);
        sel_b = sel_bytes;
        cub::DeviceSelect::Flagged(d_tmp_cub, sel_b, d_act_idx, d_keep,
                                   d_tmp_idx, d_nsel,
                                   static_cast<int>(n_active), stream);

        int new_active = 0;
        CUDA_OK(cudaMemcpyAsync(&new_active, d_nsel, sizeof(int),
                                cudaMemcpyDeviceToHost, stream));
        CUDA_OK(cudaStreamSynchronize(stream));

        size_t removed = n_active - static_cast<size_t>(new_active);
        if (opt.verbose >= 2) {
            std::fprintf(stderr, "  r=%d  n_active=%zu  removed=%zu\n",
                         round, n_active, removed);
        }

        std::swap(d_act_val, d_tmp_val);
        std::swap(d_act_idx, d_tmp_idx);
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
        // Copy tail state and partial dp to host, finish on CPU, copy back out.
        std::vector<val_t>  h_av(n_active);
        std::vector<idx_t>  h_ai(n_active);
        std::vector<rank_t> h_dp(n);
        CUDA_OK(cudaMemcpyAsync(h_av.data(), d_act_val,
                                n_active * sizeof(val_t),
                                cudaMemcpyDeviceToHost, stream));
        CUDA_OK(cudaMemcpyAsync(h_ai.data(), d_act_idx,
                                n_active * sizeof(idx_t),
                                cudaMemcpyDeviceToHost, stream));
        CUDA_OK(cudaMemcpyAsync(h_dp.data(), d_dp, n * sizeof(rank_t),
                                cudaMemcpyDeviceToHost, stream));
        CUDA_OK(cudaStreamSynchronize(stream));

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
    // ev_d2h_done is recorded AFTER the CPU fallback returns (see above), so
    // the event elapsed already includes st.ms_fallback. Don't add it again.
    st.ms_total     = ms_total;
    st.rounds_total = k_result;

    cudaEventDestroy(ev_start);
    cudaEventDestroy(ev_h2d_done);
    cudaEventDestroy(ev_gpu_done);
    cudaEventDestroy(ev_d2h_done);
    cudaFree(d_act_val);
    cudaFree(d_tmp_val);
    cudaFree(d_pmin);
    cudaFree(d_act_idx);
    cudaFree(d_tmp_idx);
    cudaFree(d_keep);
    cudaFree(d_dp);
    cudaFree(d_nsel);
    cudaFree(d_tmp_cub);

    if (stats) *stats = st;
    return k_result;
}

} // namespace lis
