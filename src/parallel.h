#pragma once
#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace koneko {
int threads();
// Sets the number of threads of parallel_for. Call it between parallel_for calls, from the thread that makes them.
void set_threads(int n);

// Runs call(ctx, i) for i in [0, n) on `workers` threads, the caller's among them. Each thread starts on a contiguous
// share of the items, so that it reads memory in order, and takes from the others' shares once its own is done.
void run_parallel(int64_t n, int workers, void (*call)(void* ctx, int64_t i), void* ctx);
// Whether this thread is inside a parallel_for, whose nested calls run on it alone.
bool in_parallel();

template <typename F> void parallel_for(int64_t n, F&& fn) {
    const int workers = (int)std::min<int64_t>(threads(), n);
    if (workers <= 1 || in_parallel()) {
        for (int64_t i = 0; i < n; i++)
            fn(i);
        return;
    }
    using Fn = std::remove_reference_t<F>;
    run_parallel(
        n, workers, [](void* f, int64_t i) { (*static_cast<Fn*>(f))(i); },
        const_cast<void*>(static_cast<const void*>(&fn)));
}
} // namespace koneko
