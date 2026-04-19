# Phase 1 tuning notes

Measured on local dev machine (RTX 4070 Laptop, sm_89, 36 SMs; i9-13900H, 20 threads). Target deployment is the cluster's A5000 (sm_86, 64 SMs, 24 GB, 768 GB/s). Expect ~1.5–2× higher throughput there on bandwidth-bound kernels.

## steal-chunk sweep — `Q=10⁵ n=1024 random` on 4070 Laptop

| chunk | kernel ms | qps |
|---|---|---|
| 1  | 174.4 | 573K  (atomic-bound) |
| 2  | 144.2 | 693K |
| 4  | 143.3 | 697K |
| 8  | 145.4 | 687K |
| 16 | 139.9 | **714K** |
| 32 | 140.2 | 713K |
| 64 | 144.5 | 692K |
| grid-strided | 141.4 | 707K |

**Default chunk=8 is fine.** Chunk=16 is marginally best; chunk=1 is meaningfully worse. Grid-strided ties the best chunk, since random queries have uniform cost and work-stealing has nothing to load-balance.

## MEDIUM kernel (TILE=2048) — `Q=10⁵ n=2048 random`

| chunk | ms | qps |
|---|---|---|
| 1  | 369.5 | 271K |
| 4  | 322.9 | 310K |
| 16 | 307.1 | 326K |
| 32 | 303.2 | **330K** |
| 64 | 320.0 | 312K |

MEDIUM delivers ~45% of SMALL's qps. Matches expectation: 1 CTA/SM (vs ~3), 2× TILE. Chunk=32 slightly preferred.

## Classifier optimizations

Path: `sortedness_sample` in `src/batch_hybrid.cpp`.

- **Baseline (`std::uniform_int_distribution`):** ~80 ms for Q=10⁵ n=1024
- **Inlined modulo:** ~47 ms
- **OpenMP parallel for over queries + per-thread RNG:** ~15–22 ms

Remaining cost is cache misses on random-access reads into each query's buffer (~800 ns/query on 20 threads).

## Bank conflicts (known, accepted for Phase 1)

SMALL kernel uses blocked shmem layout with `ITEMS=4, BLOCK=256`. Per-warp shmem reads at stride-4 cause a 4-way bank conflict (32 threads / 8 distinct banks). Estimated impact: 10–20% slowdown on the scan. Fix in Phase 2 via striped layout + `cub::BlockExchange::StripedToBlocked` before the scan.

## Known miss: Near-sorted pathology at τ_sort=0.9

On n≥1024 near-sorted, the classifier catches ~95% of queries but the 5% that slip through sit on the GPU running O(n²) and bottleneck the hybrid wall-clock. Tuning knob: `--tau-sort 0.80` catches more; `--tau-n-min 512` extends coverage to smaller queries. Sensitivity sweep is part of the cluster benchmark (`scripts/script_batch_bench`).

## Profiling (not yet done)

`ncu` (Nsight Compute) is in cluster CUDA toolkit; not in Arch's base package. To run there:

```bash
module load cuda
ncu --set full --section LaunchStats,Occupancy,MemoryWorkloadAnalysis,SchedulerStats \
    -o batch_lis.ncu-rep -f ./batch_bench --num-queries 10000 --n 1024 --pattern random --config gpu
ncu --import batch_lis.ncu-rep --print-summary
```

Expected to confirm:
- ≥40% SM occupancy on SMALL kernel (3 CTAs/SM × 256 threads = 768/1536 = 50%)
- ≥80% global load efficiency (BlockLoad<WARP_TRANSPOSE> is coalesced)
- Measurable L1 shmem bank conflicts on scan read (predicted 4-way)
- Zero real warp divergence (all branches predicated)
