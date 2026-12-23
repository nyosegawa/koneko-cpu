#pragma once
#include <algorithm>
#include <vector>

namespace koneko {
// Picks the thread count of the decode loop by timing its passes. More threads are not always faster: under a CPU quota
// the time one thread spends waiting for memory or for the others is taken from what another could have worked. The
// largest count runs first, then each smaller one for as long as the passes do not get slower.
class Tuner {
  public:
    explicit Tuner(int most) {
        for (int n = std::max(most, 1);; n = (n + 1) / 2) {
            options_.push_back(n);
            if (n == 1)
                break;
        }
        settled_ = options_.size() == 1;
    }

    int threads() const { return options_[settled_ ? best_ : trying_]; }

    bool settled() const { return settled_; }

    // Reports a pass that ran with threads() threads.
    void pass(double seconds, int rows) {
        if (settled_)
            return;
        if (rows != rows_) { // passes of different batches do not compare
            rows_ = rows;
            trying_ = best_ = 0;
            open();
        }
        if (skip_) { // the first pass after a change wakes threads and touches new memory
            skip_ = false;
            return;
        }
        passes_++;
        total_ += seconds;
        fastest_ = std::min(fastest_, seconds);
        // A throttled process pauses between passes, so only the mean of a window that spans several pauses counts
        // them. An option whose fastest pass is slower than the best mean cannot win and stops early.
        const bool hopeless = trying_ > 0 && passes_ >= 3 && fastest_ > mean_;
        if (!hopeless && (passes_ < 6 || total_ < window))
            return;
        const double mean = total_ / passes_;
        // Within the noise, fewer threads win: they leave more of a quota to the rest of the process.
        if (trying_ > 0 && (hopeless || mean > mean_ * 1.02)) {
            settled_ = true;
            return;
        }
        mean_ = trying_ > 0 ? std::min(mean, mean_) : mean;
        best_ = trying_++;
        settled_ = trying_ == options_.size();
        open();
    }

    static constexpr double window = 0.3;

  private:
    void open() {
        passes_ = 0;
        total_ = 0;
        fastest_ = 1e30;
        skip_ = true;
    }

    std::vector<int> options_;
    size_t trying_ = 0, best_ = 0;
    int rows_ = -1, passes_ = 0;
    double total_ = 0, fastest_ = 1e30, mean_ = 0;
    bool skip_ = true, settled_ = false;
};
} // namespace koneko
