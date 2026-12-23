// Sustained rates of this machine on 1 to N threads, each kept up for `seconds` so that a CPU quota shows:
//
//   probe seconds batch threads...
//
// With batch 0 it only reads, which makes it a competing reader for another run: `taskset -c 2,3 probe 600 0 2`.
// read: GB/s of 64-bit sums over memory far larger than the caches, on huge pages where the system gives them.
// stream: GB/s of ternary weights through the product kernel over 160 MB a thread, as a pass reads them.
// cached: the same kernel over 128 KB a thread, its speed without waiting for memory.
// wake: microseconds from notifying a thread asleep on a condition variable until it runs.
#include "clock.h"
#include "kernels.h"
#include "pages.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>
using namespace koneko;

namespace {
volatile uint64_t sink;

// Bytes per second summed over the threads, each running `step` (which returns the bytes it covered) until the time
// is up.
template <typename Step> double rate(int threads, double seconds, Step&& step) {
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    std::vector<double> bytes(threads), elapsed(threads);
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; t++)
        pool.emplace_back([&, t] {
            step(t);
            ready++;
            while (!go)
                std::this_thread::yield();
            double start = now(), sum = 0;
            while (now() - start < seconds)
                sum += step(t);
            bytes[t] = sum;
            elapsed[t] = now() - start;
        });
    while (ready < threads)
        std::this_thread::yield();
    go = true;
    double total = 0;
    for (int t = 0; t < threads; t++) {
        pool[t].join();
        total += bytes[t] / elapsed[t];
    }
    return total;
}

double wake() {
    std::mutex m;
    std::condition_variable cv;
    bool flag = false, stop = false;
    std::atomic<int64_t> woke{0};
    std::thread sleeper([&] {
        std::unique_lock<std::mutex> lock(m);
        for (;;) {
            cv.wait(lock, [&] { return flag || stop; });
            if (stop)
                return;
            woke = std::chrono::steady_clock::now().time_since_epoch().count();
            flag = false;
        }
    });
    std::vector<double> times;
    for (int i = 0; i < 300; i++) {
        std::this_thread::sleep_for(std::chrono::microseconds(500));
        woke = 0;
        int64_t sent;
        {
            std::lock_guard<std::mutex> lock(m);
            flag = true;
            sent = std::chrono::steady_clock::now().time_since_epoch().count();
        }
        cv.notify_one();
        while (!woke)
            ;
        times.push_back((woke - sent) * 1e6 * std::chrono::steady_clock::period::num /
                        std::chrono::steady_clock::period::den);
    }
    {
        std::lock_guard<std::mutex> lock(m);
        stop = true;
    }
    cv.notify_one();
    sleeper.join();
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "probe seconds batch threads...\n");
        return 1;
    }
    const double seconds = std::atof(argv[1]);
    const int batch = std::atoi(argv[2]);
    constexpr int blocks = 16, most = 8;
    const size_t large = size_t(160) << 20, small = 128 << 10;
    const size_t tiles = large / sizeof(Tile), groups = tiles / blocks;
    std::vector<Pages<Tile>> weights;
    std::vector<Pages<uint16_t>> scales;
    for (int t = 0; t < most; t++) {
        weights.push_back(allocate_pages<Tile>(tiles));
        scales.push_back(allocate_pages<uint16_t>(tiles * 32));
    }
    std::vector<Input> x(blocks * std::max(batch, 1));
    for (auto& a : x) {
        for (auto& w : a.word)
            w = 0x01ff7f03;
        a.correction = 5, a.scale = 0.01f;
    }
    const auto fn = kernels().multiply;
    std::printf("{\"kernels\":\"%s\",\"seconds\":%g,\"batch\":%d,\"wake_us\":%.1f}\n", kernels().name, seconds, batch,
                wake());
    for (int a = 3; a < argc; a++) {
        const int threads = std::min(most, std::atoi(argv[a]));
        // First touch by a thread of its own, with weights that are not all one value.
        static bool filled[most];
        std::vector<std::thread> fillers;
        for (int t = 0; t < threads; t++)
            if (!filled[t]) {
                filled[t] = true;
                fillers.emplace_back([&, t] {
                    auto p = (uint8_t*)weights[t].get();
                    for (size_t i = 0; i < tiles * sizeof(Tile); i++)
                        p[i] = uint8_t(i * 2654435761u >> 13) & 0x55;
                    for (size_t i = 0; i < tiles * 32; i++)
                        scales[t][i] = 0x3c00;
                });
            }
        for (auto& f : fillers)
            f.join();
        double read = rate(threads, seconds, [&](int t) {
            auto p = (const uint64_t*)weights[t].get();
            uint64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            for (size_t i = 0; i < large / 8; i += 4)
                s0 += p[i], s1 += p[i + 1], s2 += p[i + 2], s3 += p[i + 3];
            sink = s0 + s1 + s2 + s3;
            return double(large);
        });
        if (batch == 0) {
            std::printf("{\"threads\":%d,\"read_gbps\":%.1f}\n", threads, read / 1e9);
            continue;
        }
        auto product = [&](size_t count) {
            return [&, count](int t) {
                thread_local std::vector<float> y;
                y.resize(count * 32 * batch);
                fn(weights[t].get(), scales[t].get(), x.data(), blocks, count, batch, y.data(), count * 32);
                sink = uint64_t(y[0]);
                return double(count * blocks * sizeof(Tile));
            };
        };
        double stream = rate(threads, seconds, product(groups));
        double cached = rate(threads, seconds, product(small / sizeof(Tile) / blocks));
        std::printf("{\"threads\":%d,\"read_gbps\":%.1f,\"stream_gbps\":%.1f,\"cached_gbps\":%.1f}\n", threads,
                    read / 1e9, stream / 1e9, cached / 1e9);
        std::fflush(stdout);
    }
}
