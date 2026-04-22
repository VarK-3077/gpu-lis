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

        // Work-stealing loop — each worker peels off indices atomically.
        for (;;) {
            std::size_t i = job->next.fetch_add(1, std::memory_order_relaxed);
            if (i >= job->end) break;
            job->fn(i);
        }

        {
            std::lock_guard<std::mutex> lk(mu_);
            if (--active_ == 0) cv_done_.notify_one();
        }
    }
}

} // namespace lis
