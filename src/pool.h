#pragma once
#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace lis {

// A persistent thread pool with a single fork-join primitive
// `parallel_for(N, fn)`: runs fn(0) .. fn(N-1) across the pool using an
// atomic work-stealing counter. Threads sleep on a condition variable
// between jobs — they are created once at construction and live until the
// pool is destroyed.
//
// NOT thread-safe: a single logical caller drives the pool. In our bench
// and hybrid dispatcher that caller is the main thread.
class PersistentPool {
public:
    explicit PersistentPool(int num_threads);
    ~PersistentPool();

    PersistentPool(const PersistentPool&)            = delete;
    PersistentPool& operator=(const PersistentPool&) = delete;

    int size() const { return static_cast<int>(workers_.size()); }

    // Runs fn(i) for i in [0, n). Blocks until every call completes.
    // fn must be thread-safe with respect to itself for different i.
    void parallel_for(std::size_t n, std::function<void(std::size_t)> fn);

private:
    struct Job {
        std::atomic<std::size_t>          next{0};
        std::size_t                       end{0};
        std::size_t                       chunk{1};   // indices fetched per atomic
        std::function<void(std::size_t)>  fn;
    };

    void worker_loop();

    std::vector<std::thread> workers_;
    std::mutex               mu_;
    std::condition_variable  cv_work_;
    std::condition_variable  cv_done_;
    Job*                     job_        = nullptr;
    unsigned                 gen_        = 0;      // incremented per submission
    int                      active_     = 0;      // workers still processing current job
    bool                     stop_       = false;
};

} // namespace lis
