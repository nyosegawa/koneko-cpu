// The thread pool, and the thread count that the tuner settles on under a simulated CPU quota.
#include "parallel.h"
#include "tuner.h"
#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <vector>
using namespace koneko;

namespace {
// Every item runs exactly once while the number of threads goes up and down between jobs.
bool sharing() {
    std::vector<int> runs(1000);
    for (int round = 0; round < 300; round++) {
        set_threads(1 + (round * 7) % 4);
        const int n = 1 + (round * 37) % 1000;
        std::fill(runs.begin(), runs.end(), 0);
        parallel_for(n, [&](int i) { runs[i]++; });
        for (int i = 0; i < 1000; i++)
            if (runs[i] != (i < n)) {
                std::cerr << "item " << i << " of " << n << " ran " << runs[i] << " times\n";
                return false;
            }
    }
    return true;
}

// The thread count the tuner settles on when a pass with `threads` threads takes cost(threads, rows) seconds of work on
// every thread and the process may use `quota` CPUs: once a 100 ms period's share is spent it waits for the next.
int chosen(int most, double quota, const std::function<double(int, int)>& cost, int rows_after_five = 1) {
    Tuner tuner(most);
    double clock = 0, spent = 0;
    for (int pass = 0; pass < 2000 && !tuner.settled(); pass++) {
        const int n = tuner.threads(), rows = pass < 5 ? 1 : rows_after_five;
        const double start = clock, work = cost(n, rows);
        for (double left = work; left > 0;) {
            const double period_end = (std::floor(clock / 0.1) + 1) * 0.1, room = (quota * 0.1 - spent) / n;
            const double step = std::min(left, std::min(room, period_end - clock));
            clock += step;
            spent += step * n;
            left -= step;
            if (left > 0) {
                clock = period_end;
                spent = 0;
            }
        }
        tuner.pass(clock - start, rows);
    }
    return tuner.settled() ? tuner.threads() : -1;
}

bool choosing() {
    struct Case {
        const char* what;
        int most;
        double quota;
        std::function<double(int, int)> cost;
        int rows, expected;
    };

    // A second thread gains a third, as measured on EC2 for one sentence; under 1.5 CPUs it then waits a quarter of
    // the time.
    auto bound = [](int n, int) { return n == 1 ? 0.0128 : 0.0094; };
    auto nearly = [](int n, int) { return n == 1 ? 0.0105 : 0.0094; };
    const Case cases[] = {
        {"scaling work", 4, 64, [](int n, int) { return 0.012 / n; }, 1, 4},
        {"memory-bound work without a quota", 2, 64, bound, 1, 2},
        {"memory-bound work under one CPU", 2, 1.0, bound, 1, 1},
        {"memory-bound work under 1.5 CPUs", 2, 1.5, nearly, 1, 1},
        {"the same work without a quota", 2, 64, nearly, 1, 2},
        {"work that scales under 1.5 CPUs", 2, 1.5, [](int n, int) { return 0.024 / n; }, 1, 2},
        {"threads that only wait", 3, 64, [](int n, int) { return 0.010 + 0.002 * n; }, 1, 1},
        {"a batch that grows while timing", 4, 64, [](int n, int rows) { return rows == 1 ? 0.01 * n : 0.04 / n; }, 3,
         4},
    };
    for (auto& c : cases) {
        const int got = chosen(c.most, c.quota, c.cost, c.rows);
        if (got != c.expected) {
            std::cerr << "tuner chose " << got << " threads for " << c.what << ", expected " << c.expected << "\n";
            return false;
        }
    }
    return true;
}
} // namespace

int main() {
    if (!(choosing() && sharing()))
        return 1;
    std::cout << "threads ok\n";
}
