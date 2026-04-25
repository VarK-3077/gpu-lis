#include "pool.h"

namespace lis {

PersistentPool::PersistentPool(int num_threads) {
    if (num_threads < 1) num_threads = 1;
    workers_.reserve(num_threads);
    for (int t = 0; t < num_threads; ++t) {
        workers_.emplace_back([this] { worker_loop(); });
    }
}

PersistentPool::~PersistentPool() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_work_.notify_all();
    for (auto& w : workers_) {
        if (w.joinable()) w.join();
    }
}

void PersistentPool::parallel_for(std::size_t n,
                                  std::function<void(std::size_t)> fn) {
    if (n == 0) return;
    if (workers_.empty()) {
        for (std::size_t i = 0; i < n; ++i) fn(i);
        return;
    }

    Job job;
    job.next.store(0, std::memory_order_relaxed);
    job.end = n;
    // Auto chunk: aim for ~32 chunks per worker, drops atomic contention
    // ~32× without losing load-balance for skewed work.
    {
        std::size_t W = workers_.size();
        std::size_t target_chunks = W * 32;
        std::size_t c = (n + target_chunks - 1) / target_chunks;
        if (c < 1) c = 1;
        job.chunk = c;
    }
    job.fn  = std::move(fn);

    {
        std::lock_guard<std::mutex> lk(mu_);
        job_    = &job;
        active_ = static_cast<int>(workers_.size());
        ++gen_;
    }
    cv_work_.notify_all();

    {
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [this] { return active_ == 0; });
        job_ = nullptr;
    }
}

void PersistentPool::worker_loop() {
    unsigned last_seen = 0;
    for (;;) {
        Job* job = nullptr;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_work_.wait(lk, [&] { return stop_ || gen_ != last_seen; });
            if (stop_) return;
            last_seen = gen_;
            job       = job_;
        }

        // Work-stealing loop — each worker peels off a chunk atomically.
        for (;;) {
            std::size_t start = job->next.fetch_add(
                job->chunk, std::memory_order_relaxed);
            if (start >= job->end) break;
            std::size_t end = start + job->chunk;
            if (end > job->end) end = job->end;
            for (std::size_t i = start; i < end; ++i) job->fn(i);
        }

        {
            std::lock_guard<std::mutex> lk(mu_);
            if (--active_ == 0) cv_done_.notify_one();
        }
    }
}

} // namespace lis
