#ifndef __PARALLELIZE_H_
#define __PARALLELIZE_H_

#ifndef ENABLE_PARALLELISM
	#define ENABLE_PARALLELISM 1
#endif

// Backend selection:
//   _OPENMP defined (-fopenmp)  -> OpenMP backend (par_for only; _spawn/_sync
//                                  are serialized — they are not on the
//                                  unweighted-LIS hot path).
//   else                        -> Cilk Plus backend (original).
#if ENABLE_PARALLELISM && defined(_OPENMP)
	#include <omp.h>
	#include <functional>
	#include <algorithm>
	#include <sample_sort.h>
	#include <merge.h>
	#include <sequence_ops.h>
	#define _spawn
	#define _sync
	#define par_for _Pragma("omp parallel for") for
#elif ENABLE_PARALLELISM
	#include <cilk/cilk.h>
	#include <cilk/cilk_api.h>
	#include <functional>
	#include <sample_sort.h>
	#include <merge.h>
	#include <sequence_ops.h>
	#define _spawn cilk_spawn
	#define _sync cilk_sync
	#define par_for cilk_for
#else
	#define _spawn
	#define _sync
	#define par_for for
#endif

#include <utility>

template<class Iter, class Comp=std::less<>>
void parallel_sort(Iter begin, Iter end, Comp comp=Comp())
{
#if ENABLE_PARALLELISM
	pbbs::sample_sort(begin, std::distance(begin,end), comp);
#else
	std::sort(begin, end, comp);
#endif
}

#endif // __PARALLELIZE_H_
