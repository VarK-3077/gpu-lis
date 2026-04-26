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

    // Warp-ballot scan replaces CUB's BlockScan::ExclusiveSum on binary
    // keep flags. Storage: per-warp prefix + global total.
    static constexpr int N_WARPS = BLOCK / 32;
    static_assert(BLOCK % 32 == 0, "BLOCK must be a multiple of 32");
    static_assert(N_WARPS <= 32,    "cross-warp shfl scan needs N_WARPS<=32");

    struct WarpScanScratch {
        int warp_prefix[N_WARPS];   // exclusive prefix of per-warp totals
        int total;                  // grand total of keeps
    };

    union Temps {
        typename BlockLoadT::TempStorage load;
        typename ScanVal::TempStorage    scan_val;
        WarpScanScratch                  warp_scan;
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
    constexpr int N_WARPS = LisCub<BLOCK, ITEMS>::N_WARPS;

    // Padded-blocked shmem layout: stride = ITEMS+1 per thread. The extra
    // word skews bank assignment so that `s[tid*STRIDE + j]` for fixed j and
    // varying tid hits 32 distinct banks (gcd(ITEMS+1, 32) == 1 for
    // ITEMS ∈ {4, 8}). Dense `s[tid*ITEMS + j]` would alias 4- or 8-way.
    // Caller provides shmem sized BLOCK * STRIDE.
    constexpr int STRIDE = ITEMS + 1;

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
        int pos  = tid * ITEMS + j;
        int slot = tid * STRIDE + j;
        s_buf_a_val[slot] = th_val[j];
        s_buf_a_idx[slot] = (pos < n) ? static_cast<idx_t>(pos)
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
            int pos  = tid * ITEMS + j;
            int slot = tid * STRIDE + j;
            th_v[j] = (pos < s_n_active) ? s_act_val[slot]
                                         : std::numeric_limits<val_t>::max();
            th_i[j] = (pos < s_n_active) ? s_act_idx[slot]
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

        // Exclusive-sum of binary keep flags via __ballot_sync + __popc.
        // Cheaper than CUB's BlockScan<int> for binary input: a single
        // ballot+popc replaces a full warp shuffle scan. Cross-warp prefix
        // is a tiny shfl scan over N_WARPS values.
        //
        // For position (warp w, lane l, item j) the exclusive prefix is:
        //     cross_warp_prefix[w]                      // keeps in warps 0..w-1
        //   + Σ_{j'} popc(mask[j'] & lane_lt)           // warp w lanes 0..l-1, all items
        //   + Σ_{j'<j} th_keep[j']                      // lane l items 0..j-1 (private)
        int th_pos[ITEMS];
        int total_keep;
        {
            const int warp_id = tid >> 5;
            const int lane_id = tid & 31;
            const unsigned lane_lt = (1u << lane_id) - 1u;
            auto& sc = cub_tmp.warp_scan;

            // Per-(warp, item) ballot + lane positions; each lane in warp w
            // accumulates the warp's total keeps as it goes.
            int lane_pos[ITEMS];
            int my_warp_total = 0;
            #pragma unroll
            for (int j = 0; j < ITEMS; ++j) {
                unsigned mask  = __ballot_sync(0xffffffff, th_keep[j]);
                lane_pos[j]    = __popc(mask & lane_lt);
                my_warp_total += __popc(mask);
            }
            // One write per warp: the warp's total keeps.
            if (lane_id == 0) sc.warp_prefix[warp_id] = my_warp_total;
            __syncthreads();

            // Single-warp exclusive prefix scan over N_WARPS values.
            if (warp_id == 0) {
                int v = (lane_id < N_WARPS) ? sc.warp_prefix[lane_id] : 0;
                #pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    int t = __shfl_up_sync(0xffffffff, v, off);
                    if (lane_id >= off) v += t;
                }
                int total = __shfl_sync(0xffffffff, v, N_WARPS - 1);
                int t = __shfl_up_sync(0xffffffff, v, 1);
                int prefix = (lane_id == 0) ? 0 : t;
                if (lane_id < N_WARPS) sc.warp_prefix[lane_id] = prefix;
                if (lane_id == 0)      sc.total                = total;
            }
            __syncthreads();

            int cwp = sc.warp_prefix[warp_id];
            // intra_warp_pre_lane is constant in j: keeps from lanes 0..l-1
            // across ALL items in this warp.
            int intra_warp_pre_lane = 0;
            #pragma unroll
            for (int j = 0; j < ITEMS; ++j) intra_warp_pre_lane += lane_pos[j];

            // intra_lane_pre_item runs over items 0..j-1 of this lane.
            int local_pref = 0;
            #pragma unroll
            for (int j = 0; j < ITEMS; ++j) {
                th_pos[j] = cwp + intra_warp_pre_lane + local_pref;
                local_pref += th_keep[j];
            }
            total_keep = sc.total;
        }
        __syncthreads();

        // Scatter survivors to tmp buffer (predicated). Destination is a
        // logical position (0..total_keep-1); remap via the padded-blocked
        // stride to match the gather side. `ITEMS` is a compile-time
        // power-of-2 so the div/mod fold to shift/mask at -O3.
        #pragma unroll
        for (int j = 0; j < ITEMS; ++j) {
            if (th_keep[j]) {
                int dst_pos  = th_pos[j];
                int dst_slot = (dst_pos / ITEMS) * STRIDE + (dst_pos % ITEMS);
                s_tmp_val[dst_slot] = th_v[j];
                s_tmp_idx[dst_slot] = th_i[j];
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

    // Padded-blocked shmem layout; +1 per thread to eliminate bank conflict.
    constexpr int SHMEM_STRIDE = BLOCK * (ITEMS + 1);
    __shared__ val_t s_buf_a_val[SHMEM_STRIDE];
    __shared__ idx_t s_buf_a_idx[SHMEM_STRIDE];
    __shared__ val_t s_buf_b_val[SHMEM_STRIDE];
    __shared__ idx_t s_buf_b_idx[SHMEM_STRIDE];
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

    // Padded-blocked shmem layout; +1 per thread to eliminate bank conflict.
    constexpr int SHMEM_STRIDE = BLOCK * (ITEMS + 1);
    __shared__ val_t s_buf_a_val[SHMEM_STRIDE];
    __shared__ idx_t s_buf_a_idx[SHMEM_STRIDE];
    __shared__ val_t s_buf_b_val[SHMEM_STRIDE];
    __shared__ idx_t s_buf_b_idx[SHMEM_STRIDE];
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

// Helper: launch the kernel for a specific (BLOCK, ITEMS, TILE) variant on
// a caller-supplied stream. Using the default stream would force all chunks
// to serialize — pipelining needs per-chunk streams end-to-end.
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
                           cudaStream_t stream,
                           int*         grid_out)
{
    int persistent_grid = std::max(1, opt.grid_multiplier * numSMs);
    int grid = opt.use_grid_strided
             ? std::max(1, std::min<int>(num_queries, persistent_grid))
             : persistent_grid;
    if (grid_out) *grid_out = grid;

    if (opt.use_grid_strided) {
        batch_lis_kernel_grid<BLOCK, ITEMS, TILE>
            <<<grid, BLOCK, 0, stream>>>(d_data, d_q_offset, d_q_n, d_q_dp_off,
                                         num_queries, d_dp, d_k);
    } else {
        const int chunk = opt.steal_chunk > 0 ? opt.steal_chunk : 1;
        batch_lis_kernel_persistent<BLOCK, ITEMS, TILE>
            <<<grid, BLOCK, 0, stream>>>(d_data, d_q_offset, d_q_n, d_q_dp_off,
                                         num_queries, d_dp, d_k,
                                         d_counter, chunk);
    }
}

} // anonymous namespace

// Per-stream ping-pong buffer. One of these is allocated per CUDA stream;
// chunks cycle through them. While one buffer's kernel+D2H is on the GPU,
// the other buffer's H2D for the next chunk can run in parallel.
struct ChunkBuf {
    val_t*       d_data      = nullptr;
    int*         d_q_offset  = nullptr;
    int*         d_q_n       = nullptr;
    int*         d_q_dp_off  = nullptr;
    rank_t*      d_dp        = nullptr;
    rank_t*      d_k         = nullptr;
    int*         d_counter   = nullptr;
    cudaStream_t stream      = nullptr;
    int*         h_off_pin   = nullptr;   // pinned host staging for SoA descriptors
    int*         h_n_pin     = nullptr;
    int*         h_dp_off_pin = nullptr;
    bool         in_flight   = false;

    // Allocated sizes so the persistent pool can reuse without realloc when the
    // next call's needs are smaller.
    size_t       cap_chunk_Q = 0;
    int          cap_tile    = 0;
    bool         cap_has_k   = false;
};

// Persistent state kept across compute_lis_batch_gpu calls. First call
// allocates streams, device buffers, pinned host buffers; subsequent calls
// reuse them (growing monotonically if a larger allocation is needed).
// Host-register caching: we remember the last `h_data`/`h_dp_out`/
// `h_k_per_query` pointers we registered, and if the same pointer with
// size <= previously-registered is passed, we skip cudaHostRegister.
// Teardown relies on process exit.
struct PersistentBatchState {
    std::vector<ChunkBuf> bufs;
    int           num_streams = 0;

    struct RegEntry {
        const void* ptr     = nullptr;
        size_t      bytes   = 0;
    };
    RegEntry reg_data;
    RegEntry reg_dp;
    RegEntry reg_k;
};

static PersistentBatchState& get_persistent_state() {
    static PersistentBatchState state;
    return state;
}

// Estimate per-query device memory footprint. Used to derive chunk size.
static inline std::size_t per_query_bytes(int tile) {
    // data + dp (two TILE-sized arrays per query) + descriptor SoA (3 ints)
    return static_cast<std::size_t>(tile) * 2 * sizeof(val_t)
         + 3 * sizeof(int)
         + sizeof(rank_t);  // k
}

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

    // Two kernel variants (SMALL / MEDIUM) picked per-batch by max n.
    constexpr int SMALL_TILE  = 1024;
    constexpr int MEDIUM_TILE = 2048;

    int max_n = 0;
    for (size_t q = 0; q < num_queries; ++q) {
        const BatchQuery& qd = h_queries[q];
        if (qd.n > max_n) max_n = qd.n;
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

    int numSMs = 0, dev = 0;
    CUDA_OK(cudaGetDevice(&dev));
    CUDA_OK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));

    // ---- Derive chunk size ----
    // Target: each chunk ≤ opt.chunk_bytes of device memory (after accounting
    // for both ping-pong buffers). Simpler: cap one buffer to chunk_bytes.
    const int           num_streams = std::max(1, opt.num_streams);
    const std::size_t   pq_bytes    = per_query_bytes(chosen_tile);
    size_t              max_chunk_Q;
    if (opt.chunk_bytes == 0) {
        max_chunk_Q = num_queries;
    } else {
        max_chunk_Q = opt.chunk_bytes / pq_bytes;
        if (max_chunk_Q < 1) max_chunk_Q = 1;
        if (max_chunk_Q > num_queries) max_chunk_Q = num_queries;
    }

    const size_t num_chunks =
        (num_queries + max_chunk_Q - 1) / max_chunk_Q;

    if (opt.verbose >= 1) {
        std::fprintf(stderr,
                     "batch_lis: num_q=%zu max_n=%d tile=%d chunks=%zu "
                     "(chunk_Q=%zu) streams=%d grid_mul=%d mode=%s\n",
                     num_queries, max_n, chosen_tile,
                     num_chunks, max_chunk_Q, num_streams,
                     opt.grid_multiplier,
                     opt.use_grid_strided ? "grid-strided" : "persistent");
    }

    // ---- Get/grow persistent ping-pong buffers (one per stream). ----
    // Only realloc when current needs exceed prior-allocated sizes (grow-only).
    PersistentBatchState& ps = get_persistent_state();
    if (static_cast<int>(ps.bufs.size()) != num_streams) {
        // Tear down old streams/bufs that won't be reused at the new size
        // (usually this branch only fires once per process on the very first
        // call). cudaFree(nullptr) is a no-op, so we don't need to null-check.
        for (auto& b : ps.bufs) {
            if (b.stream) cudaStreamDestroy(b.stream);
            cudaFree(b.d_data);      cudaFree(b.d_q_offset);
            cudaFree(b.d_q_n);       cudaFree(b.d_q_dp_off);
            cudaFree(b.d_dp);        cudaFree(b.d_k);
            cudaFree(b.d_counter);
            cudaFreeHost(b.h_off_pin);
            cudaFreeHost(b.h_n_pin);
            cudaFreeHost(b.h_dp_off_pin);
        }
        ps.bufs.assign(num_streams, ChunkBuf{});
        ps.num_streams = num_streams;
    }

    for (auto& b : ps.bufs) {
        if (!b.stream) {
            CUDA_OK(cudaStreamCreateWithFlags(&b.stream,
                                              cudaStreamNonBlocking));
            CUDA_OK(cudaMalloc(&b.d_counter, sizeof(int)));
        }

        const bool grow_chunk =
            b.cap_chunk_Q < max_chunk_Q || b.cap_tile < chosen_tile;
        if (grow_chunk) {
            // Free old before realloc — we don't bother holding onto two
            // copies. At Q scale increases this happens once (rare).
            cudaFree(b.d_data);      b.d_data      = nullptr;
            cudaFree(b.d_q_offset);  b.d_q_offset  = nullptr;
            cudaFree(b.d_q_n);       b.d_q_n       = nullptr;
            cudaFree(b.d_q_dp_off);  b.d_q_dp_off  = nullptr;
            cudaFree(b.d_dp);        b.d_dp        = nullptr;
            cudaFreeHost(b.h_off_pin);    b.h_off_pin    = nullptr;
            cudaFreeHost(b.h_n_pin);      b.h_n_pin      = nullptr;
            cudaFreeHost(b.h_dp_off_pin); b.h_dp_off_pin = nullptr;

            CUDA_OK(cudaMalloc(&b.d_data,     sizeof(val_t)  * max_chunk_Q * chosen_tile));
            CUDA_OK(cudaMalloc(&b.d_q_offset, sizeof(int)    * max_chunk_Q));
            CUDA_OK(cudaMalloc(&b.d_q_n,      sizeof(int)    * max_chunk_Q));
            CUDA_OK(cudaMalloc(&b.d_q_dp_off, sizeof(int)    * max_chunk_Q));
            CUDA_OK(cudaMalloc(&b.d_dp,       sizeof(rank_t) * max_chunk_Q * chosen_tile));

            CUDA_OK(cudaMallocHost(&b.h_off_pin,    sizeof(int) * max_chunk_Q));
            CUDA_OK(cudaMallocHost(&b.h_n_pin,      sizeof(int) * max_chunk_Q));
            CUDA_OK(cudaMallocHost(&b.h_dp_off_pin, sizeof(int) * max_chunk_Q));

            b.cap_chunk_Q = max_chunk_Q;
            b.cap_tile    = chosen_tile;
        }

        // d_k is conditional on h_k_per_query being provided. Track whether
        // we've allocated it; reallocate if caller toggles k on/off.
        const bool need_k = (h_k_per_query != nullptr);
        if (need_k && (!b.cap_has_k || b.cap_chunk_Q > 0 && !b.d_k)) {
            if (!b.d_k)
                CUDA_OK(cudaMalloc(&b.d_k, sizeof(rank_t) * b.cap_chunk_Q));
            b.cap_has_k = true;
        } else if (need_k && b.d_k == nullptr) {
            CUDA_OK(cudaMalloc(&b.d_k, sizeof(rank_t) * b.cap_chunk_Q));
            b.cap_has_k = true;
        }
        // NOTE: we don't free d_k when the caller stops using it — cheap to
        // keep around and avoids reallocation thrash.

        b.in_flight = false;
    }
    std::vector<ChunkBuf>& bufs = ps.bufs;

    // ---- Host-register caller's h_data / h_dp_out / h_k_per_query, with a
    // small cache that skips cudaHostRegister when the SAME pointer with a
    // size <= previously-registered was used on a prior call. Caller is
    // expected to keep these buffers alive across calls; if they free
    // and reallocate, the pointer changes and we re-register.
    std::size_t h_data_bytes = 0;
    std::size_t h_dp_bytes   = 0;
    for (size_t q = 0; q < num_queries; ++q) {
        const BatchQuery& qd = h_queries[q];
        std::size_t end_d  = static_cast<std::size_t>(qd.offset)    + qd.n;
        std::size_t end_dp = static_cast<std::size_t>(qd.dp_offset) + qd.n;
        if (end_d  > h_data_bytes) h_data_bytes = end_d;
        if (end_dp > h_dp_bytes)   h_dp_bytes   = end_dp;
    }
    h_data_bytes *= sizeof(val_t);
    h_dp_bytes   *= sizeof(rank_t);
    std::size_t h_k_bytes = h_k_per_query ? sizeof(rank_t) * num_queries : 0;

    auto maybe_register = [](PersistentBatchState::RegEntry& entry,
                             const void* ptr, std::size_t bytes) {
        if (ptr == nullptr || bytes == 0) return;
        if (entry.ptr == ptr && entry.bytes >= bytes) return;  // cached
        if (entry.ptr != nullptr && entry.ptr != ptr) {
            // Different pointer than last time — unregister old one so we
            // don't leak locked pages.
            cudaHostUnregister(const_cast<void*>(entry.ptr));
            entry.ptr = nullptr; entry.bytes = 0;
        }
        if (cudaHostRegister(const_cast<void*>(ptr), bytes,
                             cudaHostRegisterDefault) == cudaSuccess) {
            entry.ptr   = ptr;
            entry.bytes = bytes;
        } else {
            cudaGetLastError();
        }
    };
    maybe_register(ps.reg_data, h_data,        h_data_bytes);
    maybe_register(ps.reg_dp,   h_dp_out,      h_dp_bytes);
    maybe_register(ps.reg_k,    h_k_per_query, h_k_bytes);

    cudaEvent_t ev_start, ev_end;
    CUDA_OK(cudaEventCreate(&ev_start));
    CUDA_OK(cudaEventCreate(&ev_end));
    CUDA_OK(cudaEventRecord(ev_start, bufs[0].stream));

    // Accumulated CUDA event times across chunks (for reporting).
    float ms_h2d_sum = 0, ms_kernel_sum = 0, ms_d2h_sum = 0;
    std::vector<cudaEvent_t> chunk_events;
    chunk_events.reserve(num_chunks * 3);

    int grid_reported = 0;

    // ---- Chunk loop ----
    for (size_t ci = 0; ci < num_chunks; ++ci) {
        size_t q_start = ci * max_chunk_Q;
        size_t q_end   = std::min(q_start + max_chunk_Q, num_queries);
        size_t chunk_Q = q_end - q_start;
        int    slot    = static_cast<int>(ci % num_streams);
        ChunkBuf& buf  = bufs[slot];

        // Wait for the previous use of this buffer (if any). This is the
        // point where the pipeline stalls if the kernel is slower than
        // the next H2D — which is what we want (kernel is the work).
        if (buf.in_flight) {
            CUDA_OK(cudaStreamSynchronize(buf.stream));
            buf.in_flight = false;
        }

        // Build per-chunk SoA descriptors in pinned memory. Input data in
        // the caller's h_data is assumed contiguous for this chunk (true for
        // the bench harness and for any naturally-packed query stream).
        int chunk_base_offset    = h_queries[q_start].offset;
        int chunk_base_dp_offset = h_queries[q_start].dp_offset;
        int chunk_data_bytes     = 0;
        int chunk_dp_bytes       = 0;
        for (size_t i = 0; i < chunk_Q; ++i) {
            const BatchQuery& qd = h_queries[q_start + i];
            buf.h_off_pin[i]    = qd.offset    - chunk_base_offset;
            buf.h_n_pin[i]      = qd.n;
            buf.h_dp_off_pin[i] = qd.dp_offset - chunk_base_dp_offset;
            int end_d  = buf.h_off_pin[i]    + qd.n;
            int end_dp = buf.h_dp_off_pin[i] + qd.n;
            if (end_d  > chunk_data_bytes) chunk_data_bytes = end_d;
            if (end_dp > chunk_dp_bytes)   chunk_dp_bytes   = end_dp;
        }

        cudaEvent_t e_h2d0, e_h2d1, e_kern, e_d2h;
        CUDA_OK(cudaEventCreate(&e_h2d0));
        CUDA_OK(cudaEventCreate(&e_h2d1));
        CUDA_OK(cudaEventCreate(&e_kern));
        CUDA_OK(cudaEventCreate(&e_d2h));
        chunk_events.push_back(e_h2d0);
        chunk_events.push_back(e_h2d1);
        chunk_events.push_back(e_kern);
        chunk_events.push_back(e_d2h);

        // H2D
        CUDA_OK(cudaEventRecord(e_h2d0, buf.stream));
        CUDA_OK(cudaMemcpyAsync(buf.d_data,
                                h_data + chunk_base_offset,
                                sizeof(val_t) * chunk_data_bytes,
                                cudaMemcpyHostToDevice, buf.stream));
        CUDA_OK(cudaMemcpyAsync(buf.d_q_offset, buf.h_off_pin,
                                sizeof(int) * chunk_Q,
                                cudaMemcpyHostToDevice, buf.stream));
        CUDA_OK(cudaMemcpyAsync(buf.d_q_n, buf.h_n_pin,
                                sizeof(int) * chunk_Q,
                                cudaMemcpyHostToDevice, buf.stream));
        CUDA_OK(cudaMemcpyAsync(buf.d_q_dp_off, buf.h_dp_off_pin,
                                sizeof(int) * chunk_Q,
                                cudaMemcpyHostToDevice, buf.stream));
        CUDA_OK(cudaMemsetAsync(buf.d_counter, 0, sizeof(int), buf.stream));
        CUDA_OK(cudaEventRecord(e_h2d1, buf.stream));

        // Kernel (selects variant by chosen_tile at compile time via template)
        int grid_local = 0;
        if (chosen_tile == SMALL_TILE) {
            launch_variant<256, 4, 1024>(
                buf.d_data, buf.d_q_offset, buf.d_q_n, buf.d_q_dp_off,
                static_cast<int>(chunk_Q),
                buf.d_dp, buf.d_k, buf.d_counter, numSMs, opt,
                buf.stream, &grid_local);
        } else {
            launch_variant<256, 8, 2048>(
                buf.d_data, buf.d_q_offset, buf.d_q_n, buf.d_q_dp_off,
                static_cast<int>(chunk_Q),
                buf.d_dp, buf.d_k, buf.d_counter, numSMs, opt,
                buf.stream, &grid_local);
        }
        grid_reported = grid_local;
        CUDA_OK(cudaEventRecord(e_kern, buf.stream));

        // D2H: contiguous region of dp for this chunk.
        CUDA_OK(cudaMemcpyAsync(h_dp_out + chunk_base_dp_offset,
                                buf.d_dp,
                                sizeof(rank_t) * chunk_dp_bytes,
                                cudaMemcpyDeviceToHost, buf.stream));
        if (h_k_per_query) {
            CUDA_OK(cudaMemcpyAsync(h_k_per_query + q_start, buf.d_k,
                                    sizeof(rank_t) * chunk_Q,
                                    cudaMemcpyDeviceToHost, buf.stream));
        }
        CUDA_OK(cudaEventRecord(e_d2h, buf.stream));

        buf.in_flight = true;
    }

    // ---- Wait for all chunks to finish, then accumulate event times ----
    for (auto& b : bufs) {
        if (b.in_flight) {
            CUDA_OK(cudaStreamSynchronize(b.stream));
            b.in_flight = false;
        }
    }
    CUDA_OK(cudaEventRecord(ev_end, bufs[0].stream));
    CUDA_OK(cudaEventSynchronize(ev_end));

    for (size_t i = 0; i + 3 < chunk_events.size(); i += 4) {
        float ms;
        CUDA_OK(cudaEventElapsedTime(&ms, chunk_events[i],   chunk_events[i+1])); ms_h2d_sum    += ms;
        CUDA_OK(cudaEventElapsedTime(&ms, chunk_events[i+1], chunk_events[i+2])); ms_kernel_sum += ms;
        CUDA_OK(cudaEventElapsedTime(&ms, chunk_events[i+2], chunk_events[i+3])); ms_d2h_sum    += ms;
    }
    float ms_total = 0;
    CUDA_OK(cudaEventElapsedTime(&ms_total, ev_start, ev_end));
    st.ms_h2d    = ms_h2d_sum;
    st.ms_kernel = ms_kernel_sum;
    st.ms_d2h    = ms_d2h_sum;
    st.ms_total  = ms_total;
    st.num_ctas  = grid_reported;

    // ---- Cleanup ----
    // Streams, device buffers, pinned host staging, and host-register state
    // persist across calls (see PersistentBatchState). We only tear down
    // per-call event objects here.
    for (auto e : chunk_events) cudaEventDestroy(e);
    cudaEventDestroy(ev_start);
    cudaEventDestroy(ev_end);

    if (stats) *stats = st;
}

} // namespace lis
