#include "parallel.h"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>
#if defined(__x86_64__)
#include <immintrin.h>
#endif
namespace koneko {
namespace {
constexpr int most_threads = 256;
thread_local bool inside = false;

inline void relax() {
#if defined(__x86_64__)
    _mm_pause();
#elif defined(__aarch64__)
    __asm__ __volatile__("yield");
#endif
}

// A pass has a few hundred jobs with microseconds between them. Waking a sleeping thread took 50 to 100 microseconds
// on the VMs measured, more than a job's share of work, so a thread first waits awake for about this long. It sleeps
// afterwards: an idle spinning thread would spend the CPU quota of a container.
constexpr auto patience = std::chrono::microseconds(200);

template <typename Done> bool spin(Done&& done) {
    auto start = std::chrono::steady_clock::now();
    for (int round = 0;; round++) {
        for (int i = 0; i < 64; i++) {
            if (done())
                return true;
            relax();
        }
        if (std::chrono::steady_clock::now() - start > patience)
            return false;
        // With more threads than CPUs, the thread waited for may be the one this spin keeps off its CPU.
        if (round >= 8)
            std::this_thread::yield();
    }
}

struct alignas(64) Share {
    std::atomic<int64_t> next;
    int64_t end;
    std::atomic<uint64_t> answered; // the last job this share's thread finished
};

class Pool {
  public:
    ~Pool() {
        {
            std::lock_guard<std::mutex> lock(m_);
            stop_ = true;
            job_number_++;
            state_.store(job_number_ << 16);
        }
        wake_.notify_all();
        park_.notify_all();
        for (auto& t : threads_)
            t.join();
    }

    // Threads 1 to n - 1 answer every job from now on; the others sleep until the limit rises again.
    void limit(int n) {
        std::lock_guard<std::mutex> job(job_);
        limit_.store(n);
        while ((int)threads_.size() < n - 1)
            threads_.emplace_back([this, id = (int)threads_.size() + 1] { loop(id); });
        std::lock_guard<std::mutex> lock(m_);
        park_.notify_all();
    }

    void run(int64_t n, int workers, void (*call)(void*, int64_t), void* ctx) {
        std::lock_guard<std::mutex> job(job_);
        for (int w = 0; w < workers; w++) {
            shares_[w].next.store(n * w / workers, std::memory_order_relaxed);
            shares_[w].end = n * (w + 1) / workers;
        }
        call_ = call;
        ctx_ = ctx;
        workers_ = workers;
        // The job's number and the limit it was published under, in one word: a thread under that limit answers the
        // job, and the next job waits for it, so that none reads these fields while they are written. A thread that
        // the limit left out at the time sees so from the word alone.
        const uint64_t number = ++job_number_;
        const int counted = limit_.load();
        state_.store(number << 16 | counted);
        if (sleepers_.load() > 0) {
            std::lock_guard<std::mutex> lock(m_);
            wake_.notify_all();
        }
        inside = true;
        work(0);
        inside = false;
        auto answered = [&] {
            for (int id = 1; id < counted; id++)
                if (shares_[id].answered.load() != number)
                    return false;
            return true;
        };
        if (!spin(answered)) {
            std::unique_lock<std::mutex> lock(m_);
            waiting_.store(true);
            // Under heavy contention a missed notification must not stall an entire batch.
            while (!done_.wait_for(lock, std::chrono::milliseconds(50), answered))
                wake_.notify_all();
            waiting_.store(false);
        }
    }

  private:
    void work(int id) {
        for (int k = 0; k < workers_; k++) {
            auto& share = shares_[(id + k) % workers_];
            for (int64_t i; (i = share.next.fetch_add(1, std::memory_order_relaxed)) < share.end;)
                call_(ctx_, i);
        }
    }

    void loop(int id) {
        inside = true;
        uint64_t seen = 0;
        for (;;) {
            if (id >= limit_.load()) {
                std::unique_lock<std::mutex> lock(m_);
                park_.wait(lock, [&] { return stop_ || id < limit_.load(); });
            }
            auto fresh = [&] { return state_.load() != seen; };
            if (!spin(fresh)) {
                std::unique_lock<std::mutex> lock(m_);
                sleepers_.fetch_add(1);
                wake_.wait(lock, fresh);
                sleepers_.fetch_sub(1);
            }
            if (stop_)
                return;
            seen = state_.load(std::memory_order_acquire);
            if (id >= int(seen & 0xffff))
                continue;
            if (id < workers_)
                work(id);
            shares_[id].answered.store(seen >> 16);
            if (waiting_.load()) {
                std::lock_guard<std::mutex> lock(m_);
                done_.notify_one();
            }
        }
    }

    std::mutex job_, m_;
    std::condition_variable wake_, done_, park_;
    std::vector<std::thread> threads_;
    Share shares_[most_threads] = {};
    void (*call_)(void*, int64_t) = nullptr;
    void* ctx_ = nullptr;
    int workers_ = 0;
    uint64_t job_number_ = 0;
    std::atomic<uint64_t> state_{0};
    std::atomic<int> sleepers_{0}, limit_{1};
    std::atomic<bool> waiting_{false}, stop_{false};
};

Pool& pool() {
    static Pool p;
    return p;
}

int configured = 1;
} // namespace

bool in_parallel() {
    return inside;
}

void run_parallel(int64_t n, int workers, void (*call)(void* ctx, int64_t i), void* ctx) {
    pool().run(n, workers, call, ctx);
}

int threads() {
    return configured;
}

void set_threads(int n) {
    configured = std::clamp(n, 1, most_threads);
    pool().limit(configured);
}
} // namespace koneko
