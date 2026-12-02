# GPU-LIS

Parallel Longest Increasing Subsequence on the GPU.

The Longest Increasing Subsequence (LIS) problem has an impressive state-of-the-art parallel CPU algorithm, vEB-LIS (Gu et al., SPAA'23), but no published GPU algorithm. The reason is that the problem turns inherently sequential when the answer is long. This repository is our attempt at one: a simple GPU algorithm that is fast when the answer is short, and that notices when it is not and hands the work to the CPU.

This was a project by Kada Varshith and Siripuru Abhiram under Prof. Sathish Vadhiyar (CDS, IISc), January to April 2026. The full write-up is in the [report](https://drive.google.com/file/d/1RHDLGXhuZV70CY4xsrTisLAFbZplC26o/view?usp=sharing).

## The idea

We use `k` for the LIS length, which is the final answer.

**Round decomposition.** In round `r`, the elements of rank `r` are exactly the prefix minima of whatever is left of the array. So each round is one parallel prefix-min scan and one compaction, and the number of rounds is `k`. This is simple and cache-friendly, but it means the cost grows with `k`.

**Adaptive fallback.** When the answer is long (a sorted or nearly sorted input), every round removes only a handful of elements and the GPU does a lot of work for nothing. We watch how much each round removes over a small rolling window. Once that drops below a threshold, we copy what is left back to the host and finish with the sequential patience-sort algorithm.

**Batched LIS.** Many applications need a huge number of small LIS queries, not one big one. Seed chaining in genome aligners is an example. Launching one kernel per query loses to a single CPU thread here, because the launch overhead is larger than the work. So we use one persistent kernel in which every block pulls queries from a shared counter, and a hybrid dispatcher that estimates how sorted each query is and sends the large, strongly sorted ones to a CPU pool while the GPU handles the rest. Both run at the same time.

## Results

Measured on an NVIDIA A5000 with a 36-core Xeon Platinum 8352V.

| Setting | Result |
|---|---|
| Single query, `n = 10^8`, low to mid `k` | up to ~14× faster than sequential, up to ~22× faster than vEB-LIS |
| Single query, `n = 10^8`, `k = n` (sorted input) | within ~22% of sequential, and still 4–5× faster than vEB-LIS |
| Batched, up to `10^6` queries of up to 2048 elements | up to 32× faster than sequential; the hybrid beats both the pure CPU and the pure GPU version on mixed workloads |

The vEB-LIS timings are scaled as described in the report.

Two things surprised us along the way. A 36-thread CPU pool can lose to a single thread when each task is trivial. And a plain sequential pass over adjacent pairs is a better sortedness estimate than random sampling, because the prefetcher streams it perfectly while random reads thrash the cache.

## Layout

| Path | What it is |
|---|---|
| `src/lis_gpu.cu` | single-query GPU LIS with the adaptive fallback |
| `src/lis_cpu.cpp` | sequential patience sort, used as the baseline and as the fallback |
| `src/batch_gpu.cu` | batched LIS in a persistent kernel |
| `src/batch_hybrid.cpp` | sortedness classifier and the CPU/GPU dispatcher |
| `src/pool.cpp` | CPU thread pool with chunked work stealing |
| `src/bench.cu`, `src/batch_bench.cu` | benchmark drivers |
| `scripts/` | the SLURM scripts we used for the sweeps |
| `TUNING.md` | notes from tuning the batched kernel |
| `nLogn-LIS/` | the vEB-LIS baseline (see below) |

## Build and run

You need the CUDA toolkit (`nvcc`), a C++17 compiler with OpenMP, and an NVIDIA GPU.

```
make                         # builds bench_lis and batch_bench
make NVCC_ARCH=-arch=sm_89   # if your GPU is not sm_86
```

Single query:

```
./bench_lis -n 100000000 -p random --seq --verify
./bench_lis -n 100000000 -p sorted --seq
```

Batched:

```
./batch_bench --num-queries 1000000 --n 1024 --config hybrid --verify
./batch_bench --num-queries 1000000 --n 1024 --config hybrid --mix "random:0.5,sorted:0.5"
```

Both binaries print all their options with `-h`.

## The baseline is not ours

`nLogn-LIS/` is the vEB-LIS implementation from [ucrparlay/Parallel-LIS](https://github.com/ucrparlay/Parallel-LIS) (MIT licence), by the authors of the SPAA'23 paper. It is included only so that the comparison can be reproduced. Everything under `src/` and `scripts/` is ours.

## References

- Y. Gu, Z. Men, Z. Shen, Y. Sun, Z. Wan. *Parallel Longest Increasing Subsequence and van Emde Boas Trees.* SPAA 2023.
- M. L. Fredman. *On computing the length of longest increasing subsequences.* Discrete Mathematics, 1975.
