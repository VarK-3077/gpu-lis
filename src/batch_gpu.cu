#include "batch_gpu.cuh"

#include <cub/cub.cuh>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#define CUDA_OK(x)                                                             \
    do {                                                                       \
        cudaError_t _e = (x);                                                  \
        if (_e != cudaSuccess) {                                               \
            std::fprintf(stderr, "CUDA %s:%d %s\n", __FILE__, __LINE__,        \
                         cudaGetErrorString(_e));                              \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

namespace lis {
namespace {

struct MinOp {
    __host__ __device__ __forceinline__ val_t operator()(val_t a, val_t b) const {
        return a < b ? a : b;
    }
};

// Typedef bundle for CUB block primitives so both kernel variants share them.
template <int BLOCK, int ITEMS>
struct LisCub {
    using BlockLoadT = cub::BlockLoad<val_t, BLOCK, ITEMS,
                                      cub::BLOCK_LOAD_WARP_TRANSPOSE>;
    using ScanVal    = cub::BlockScan<val_t, BLOCK, cub::BLOCK_SCAN_WARP_SCANS>;
    using ScanInt    = cub::BlockScan<int,   BLOCK, cub::BLOCK_SCAN_WARP_SCANS>;

    union Temps {
        typename BlockLoadT::TempStorage load;
        typename ScanVal::TempStorage    scan_val;
        typename ScanInt::TempStorage    scan_int;
    };
};

// Round-based LIS for a single query, operating entirely in shared memory.
//   * Coalesced load via BlockLoad<WARP_TRANSPOSE>, blocked arrangement in regs.
//   * Inclusive prefix-min BlockScan -> mark prefix-minima -> scatter-compact.
//   * Double-buffered with pointer swap each round.
// Caller provides all shared-memory buffers and the CUB TempStorage union.
template <int BLOCK, int ITEMS, int TILE>
__device__ __forceinline__ void process_one_query(
    int                         qid,
    const val_t*  __restrict__  g_data,
    const int*    __restrict__  q_offset,
    const int*    __restrict__  q_n,
    const int*    __restrict__  q_dp_offset,
    rank_t*       __restrict__  g_dp,
    rank_t*       __restrict__  g_k,
    val_t*                      s_buf_a_val,
    idx_t*                      s_buf_a_idx,
    val_t*                      s_buf_b_val,
    idx_t*                      s_buf_b_idx,
    int&                        s_n_active,
    typename LisCub<BLOCK, ITEMS>::Temps& cub_tmp)
{
    using BlockLoadT = typename LisCub<BLOCK, ITEMS>::BlockLoadT;
    using ScanVal    = typename LisCub<BLOCK, ITEMS>::ScanVal;
    using ScanInt    = typename LisCub<BLOCK, ITEMS>::ScanInt;

    const int tid    = threadIdx.x;
    const int offset = q_offset[qid];
    const int n      = q_n[qid];
    const int dp_off = q_dp_offset[qid];

    // ---- Initial load: global -> registers (coalesced) -> shared ----
    val_t th_val[ITEMS];
    BlockLoadT(cub_tmp.load).Load(g_data + offset, th_val, n,
                                  std::numeric_limits<val_t>::max());
    __syncthreads();  // cub_tmp aliased with scan temps below

    #pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        int pos = tid * ITEMS + j;
        s_buf_a_val[pos] = th_val[j];
        s_buf_a_idx[pos] = (pos < n) ? static_cast<idx_t>(pos)
                                     : static_cast<idx_t>(-1);
    }
    if (tid == 0) s_n_active = n;
    __syncthreads();

    // ---- Round loop ----
    val_t* s_act_val = s_buf_a_val;
    idx_t* s_act_idx = s_buf_a_idx;
    val_t* s_tmp_val = s_buf_b_val;
    idx_t* s_tmp_idx = s_buf_b_idx;

    rank_t round = 0;
    while (s_n_active > 0) {
        ++round;

        // Gather per-thread slice of active buffer into registers.
        val_t th_v[ITEMS];
        idx_t th_i[ITEMS];
        #pragma unroll
        for (int j = 0; j < ITEMS; ++j) {
            int pos = tid * ITEMS + j;
            th_v[j] = (pos < s_n_active) ? s_act_val[pos]
                                         : std::numeric_limits<val_t>::max();
            th_i[j] = (pos < s_n_active) ? s_act_idx[pos]
                                         : static_cast<idx_t>(-1);
        }

        // Inclusive prefix-min across the block.
        val_t th_pmin[ITEMS];
        val_t aggregate;
        ScanVal(cub_tmp.scan_val).InclusiveScan(th_v, th_pmin, MinOp{},
                                                aggregate);
        __syncthreads();  // cub_tmp reused by the exclusive-sum scan below

        // Mark prefix-minima, write their dp, build keep flags.
        int th_keep[ITEMS];
        #pragma unroll
        for (int j = 0; j < ITEMS; ++j) {
            int  pos      = tid * ITEMS + j;
            bool in_range = (pos < s_n_active);
            bool is_r     = in_range && (th_v[j] == th_pmin[j]);
            if (is_r) g_dp[dp_off + th_i[j]] = round;
            th_keep[j] = in_range && !is_r ? 1 : 0;
        }

        // Exclusive-sum of keep flags -> scatter position for each survivor.
        int th_pos[ITEMS];
        int total_keep;
        ScanInt(cub_tmp.scan_int).ExclusiveSum(th_keep, th_pos, total_keep);
        __syncthreads();

        // Scatter survivors to tmp buffer (predicated).
        #pragma unroll
        for (int j = 0; j < ITEMS; ++j) {
            if (th_keep[j]) {
                int dst = th_pos[j];
                s_tmp_val[dst] = th_v[j];
                s_tmp_idx[dst] = th_i[j];
            }
        }
        __syncthreads();

        // Swap active <-> tmp pointers; update n_active.
        { val_t* t = s_act_val; s_act_val = s_tmp_val; s_tmp_val = t; }
        { idx_t* t = s_act_idx; s_act_idx = s_tmp_idx; s_tmp_idx = t; }
        if (tid == 0) s_n_active = total_keep;
        __syncthreads();
    }

    if (g_k != nullptr && tid == 0) g_k[qid] = round;
    // Caller is responsible for a trailing __syncthreads() before the next
    // query starts (since we reuse shared state).
}

// Grid-strided dispatch: `grid` fixed, each CTA iterates qid = blockIdx.x,
// +gridDim.x each step. No atomics. Best when per-query cost is uniform and
// grid already covers num_queries well.
template <int BLOCK, int ITEMS, int TILE>
__global__ __launch_bounds__(BLOCK)
void batch_lis_kernel_grid(const val_t*  __restrict__ g_data,
                           const int*    __restrict__ q_offset,
                           const int*    __restrict__ q_n,
                           const int*    __restrict__ q_dp_offset,
                           int                        num_queries,
                           rank_t*       __restrict__ g_dp,
                           rank_t*       __restrict__ g_k)
{
    static_assert(BLOCK * ITEMS == TILE, "TILE must equal BLOCK * ITEMS");

    __shared__ val_t s_buf_a_val[TILE];
    __shared__ idx_t s_buf_a_idx[TILE];
    __shared__ val_t s_buf_b_val[TILE];
    __shared__ idx_t s_buf_b_idx[TILE];
    __shared__ int   s_n_active;
    __shared__ typename LisCub<BLOCK, ITEMS>::Temps cub_tmp;

    for (int qid = blockIdx.x; qid < num_queries; qid += gridDim.x) {
        process_one_query<BLOCK, ITEMS, TILE>(
            qid, g_data, q_offset, q_n, q_dp_offset, g_dp, g_k,
            s_buf_a_val, s_buf_a_idx, s_buf_b_val, s_buf_b_idx,
            s_n_active, cub_tmp);
        __syncthreads();  // all threads done with this query before next load
    }
}

// Persistent work-stealing dispatch: launch `grid = 2 * numSMs`. Each CTA
// atomically claims a batch of `steal_chunk` query ids from a shared counter,
// then processes them. Better load balance when per-query costs vary.
template <int BLOCK, int ITEMS, int TILE>
__global__ __launch_bounds__(BLOCK)
void batch_lis_kernel_persistent(const val_t*  __restrict__ g_data,
                                 const int*    __restrict__ q_offset,
                                 const int*    __restrict__ q_n,
                                 const int*    __restrict__ q_dp_offset,
                                 int                        num_queries,
                                 rank_t*       __restrict__ g_dp,
                                 rank_t*       __restrict__ g_k,
                                 int*          __restrict__ g_counter,
                                 int                        steal_chunk)
{
    static_assert(BLOCK * ITEMS == TILE, "TILE must equal BLOCK * ITEMS");

    __shared__ val_t s_buf_a_val[TILE];
    __shared__ idx_t s_buf_a_idx[TILE];
    __shared__ val_t s_buf_b_val[TILE];
    __shared__ idx_t s_buf_b_idx[TILE];
    __shared__ int   s_n_active;
    __shared__ int   s_base;
    __shared__ typename LisCub<BLOCK, ITEMS>::Temps cub_tmp;

    while (true) {
        if (threadIdx.x == 0) s_base = atomicAdd(g_counter, steal_chunk);
        __syncthreads();
        if (s_base >= num_queries) return;

        for (int c = 0; c < steal_chunk; ++c) {
            int qid = s_base + c;
            if (qid >= num_queries) break;
            process_one_query<BLOCK, ITEMS, TILE>(
                qid, g_data, q_offset, q_n, q_dp_offset, g_dp, g_k,
                s_buf_a_val, s_buf_a_idx, s_buf_b_val, s_buf_b_idx,
                s_n_active, cub_tmp);
            __syncthreads();
        }
    }
}

// Helper: launch the kernel for a specific (BLOCK, ITEMS, TILE) variant.
// All callers pass the same device pointers; only the template params differ.
template <int BLOCK, int ITEMS, int TILE>
static void launch_variant(const val_t* d_data,
                           const int*   d_q_offset,
                           const int*   d_q_n,
                           const int*   d_q_dp_off,
                           int          num_queries,
                           rank_t*      d_dp,
                           rank_t*      d_k,
                           int*         d_counter,
                           int          numSMs,
                           const BatchGpuOptions& opt,
                           int*         grid_out)
{
    int persistent_grid = std::max(1, opt.grid_multiplier * numSMs);
    int grid = opt.use_grid_strided
             ? std::max(1, std::min<int>(num_queries, persistent_grid))
             : persistent_grid;
    if (grid_out) *grid_out = grid;

    if (opt.use_grid_strided) {
        batch_lis_kernel_grid<BLOCK, ITEMS, TILE>
            <<<grid, BLOCK>>>(d_data, d_q_offset, d_q_n, d_q_dp_off,
                              num_queries, d_dp, d_k);
    } else {
        const int chunk = opt.steal_chunk > 0 ? opt.steal_chunk : 1;
        batch_lis_kernel_persistent<BLOCK, ITEMS, TILE>
            <<<grid, BLOCK>>>(d_data, d_q_offset, d_q_n, d_q_dp_off,
                              num_queries, d_dp, d_k, d_counter, chunk);
    }
}

} // anonymous namespace

void compute_lis_batch_gpu(const val_t*      h_data,
                           const BatchQuery* h_queries,
                           size_t            num_queries,
                           rank_t*           h_dp_out,
                           rank_t*           h_k_per_query,
                           const BatchGpuOptions& opt,
                           BatchGpuStats*    stats)
{
    BatchGpuStats st{};
    st.num_queries = static_cast<int>(num_queries);

    if (num_queries == 0) {
        if (stats) *stats = st;
        return;
    }

    // Phase 1 supports two kernel variants:
    //   SMALL:  BLOCK=256, ITEMS=4, TILE=1024  (~16 KB shmem, ~2-3 CTAs/SM)
    //   MEDIUM: BLOCK=256, ITEMS=8, TILE=2048  (~32 KB shmem, 1 CTA/SM)
    // Chosen per-batch by max query size. Step 5's hybrid dispatcher can do
    // proper bucketed 2-launch splits; this launcher picks one bucket.
    constexpr int SMALL_TILE  = 1024;
    constexpr int MEDIUM_TILE = 2048;

    int max_n       = 0;
    int data_extent = 0;
    int dp_extent   = 0;
    for (size_t q = 0; q < num_queries; ++q) {
        const BatchQuery& qd = h_queries[q];
        if (qd.n > max_n) max_n = qd.n;
        int end_d  = qd.offset    + qd.n;
        int end_dp = qd.dp_offset + qd.n;
        if (end_d  > data_extent) data_extent = end_d;
        if (end_dp > dp_extent)   dp_extent   = end_dp;
        st.total_elements += qd.n;
    }
    st.max_n = max_n;
    const int chosen_tile = (max_n <= SMALL_TILE) ? SMALL_TILE : MEDIUM_TILE;
    st.tile = chosen_tile;

    if (max_n > MEDIUM_TILE) {
        std::fprintf(stderr,
                     "compute_lis_batch_gpu: max query n=%d exceeds MEDIUM "
                     "TILE=%d\n", max_n, MEDIUM_TILE);
        std::exit(1);
    }

    val_t*  d_data      = nullptr;
    int*    d_q_offset  = nullptr;
    int*    d_q_n       = nullptr;
    int*    d_q_dp_off  = nullptr;
    rank_t* d_dp        = nullptr;
    rank_t* d_k         = nullptr;
    int*    d_counter   = nullptr;

    CUDA_OK(cudaMalloc(&d_data,     sizeof(val_t)  * data_extent));
    CUDA_OK(cudaMalloc(&d_q_offset, sizeof(int)    * num_queries));
    CUDA_OK(cudaMalloc(&d_q_n,      sizeof(int)    * num_queries));
    CUDA_OK(cudaMalloc(&d_q_dp_off, sizeof(int)    * num_queries));
    CUDA_OK(cudaMalloc(&d_dp,       sizeof(rank_t) * dp_extent));
    if (h_k_per_query)
        CUDA_OK(cudaMalloc(&d_k, sizeof(rank_t) * num_queries));
    CUDA_OK(cudaMalloc(&d_counter, sizeof(int)));

    CUDA_OK(cudaMemsetAsync(d_dp, 0, sizeof(rank_t) * dp_extent));
    CUDA_OK(cudaMemsetAsync(d_counter, 0, sizeof(int)));

    std::vector<int> h_off(num_queries);
    std::vector<int> h_n(num_queries);
    std::vector<int> h_dpoff(num_queries);
    for (size_t q = 0; q < num_queries; ++q) {
        h_off  [q] = h_queries[q].offset;
        h_n    [q] = h_queries[q].n;
        h_dpoff[q] = h_queries[q].dp_offset;
    }

    cudaEvent_t ev0, ev1, ev2, ev3;
    CUDA_OK(cudaEventCreate(&ev0));
    CUDA_OK(cudaEventCreate(&ev1));
    CUDA_OK(cudaEventCreate(&ev2));
    CUDA_OK(cudaEventCreate(&ev3));
    CUDA_OK(cudaEventRecord(ev0));

    CUDA_OK(cudaMemcpyAsync(d_data,     h_data,         sizeof(val_t) * data_extent, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpyAsync(d_q_offset, h_off.data(),   sizeof(int)   * num_queries, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpyAsync(d_q_n,      h_n.data(),     sizeof(int)   * num_queries, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpyAsync(d_q_dp_off, h_dpoff.data(), sizeof(int)   * num_queries, cudaMemcpyHostToDevice));
    CUDA_OK(cudaEventRecord(ev1));

    int numSMs = 0, dev = 0;
    CUDA_OK(cudaGetDevice(&dev));
    CUDA_OK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));

    int grid = 0;
    if (chosen_tile == SMALL_TILE) {
        launch_variant<256, 4, 1024>(d_data, d_q_offset, d_q_n, d_q_dp_off,
                                     static_cast<int>(num_queries),
                                     d_dp, d_k, d_counter, numSMs, opt, &grid);
    } else {
        launch_variant<256, 8, 2048>(d_data, d_q_offset, d_q_n, d_q_dp_off,
                                     static_cast<int>(num_queries),
                                     d_dp, d_k, d_counter, numSMs, opt, &grid);
    }
    st.num_ctas = grid;

    if (opt.verbose >= 1) {
        std::fprintf(stderr,
                     "batch_lis: num_q=%zu max_n=%d tile=%d grid=%d (%d SMs) "
                     "mode=%s chunk=%d\n",
                     num_queries, max_n, chosen_tile, grid, numSMs,
                     opt.use_grid_strided ? "grid-strided" : "persistent",
                     opt.steal_chunk);
    }
    CUDA_OK(cudaEventRecord(ev2));

    CUDA_OK(cudaMemcpyAsync(h_dp_out, d_dp, sizeof(rank_t) * dp_extent,
                            cudaMemcpyDeviceToHost));
    if (h_k_per_query) {
        CUDA_OK(cudaMemcpyAsync(h_k_per_query, d_k,
                                sizeof(rank_t) * num_queries,
                                cudaMemcpyDeviceToHost));
    }
    CUDA_OK(cudaEventRecord(ev3));
    CUDA_OK(cudaEventSynchronize(ev3));

    float ms_h2d = 0, ms_k = 0, ms_d2h = 0, ms_total = 0;
    CUDA_OK(cudaEventElapsedTime(&ms_h2d,   ev0, ev1));
    CUDA_OK(cudaEventElapsedTime(&ms_k,     ev1, ev2));
    CUDA_OK(cudaEventElapsedTime(&ms_d2h,   ev2, ev3));
    CUDA_OK(cudaEventElapsedTime(&ms_total, ev0, ev3));
    st.ms_h2d    = ms_h2d;
    st.ms_kernel = ms_k;
    st.ms_d2h    = ms_d2h;
    st.ms_total  = ms_total;

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaEventDestroy(ev2);
    cudaEventDestroy(ev3);
    cudaFree(d_data);
    cudaFree(d_q_offset);
    cudaFree(d_q_n);
    cudaFree(d_q_dp_off);
    cudaFree(d_dp);
    if (d_k) cudaFree(d_k);
    cudaFree(d_counter);

    if (stats) *stats = st;
}

} // namespace lis
