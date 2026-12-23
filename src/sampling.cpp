#include "sampling.h"
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>

namespace koneko {
namespace {

constexpr float excluded = -std::numeric_limits<float>::infinity();

void penalize_run(std::vector<float>& scores, const Ids& history, const SamplingSettings& s) {
    if (history.empty() || !is_speech(history.back()) || s.run_penalty == 0)
        return;
    int run = 0;
    for (auto it = history.rbegin(); it != history.rend() && *it == history.back(); ++it)
        run++;
    if (run >= s.grace)
        scores.at(history.back() - first_output) -= (run - s.grace + 1) * s.run_penalty;
}

void penalize_repetition(std::vector<float>& scores, const Ids& history, const SamplingSettings& s) {
    if (s.repetition == 1)
        return;
    const size_t begin = s.window > 0 && history.size() > size_t(s.window) ? history.size() - s.window : 0;
    std::vector<bool> seen(scores.size());
    for (size_t i = begin; i < history.size(); i++) {
        const int id = history[i], at = id - first_output;
        if (is_end(id) || id == silence || seen.at(at))
            continue;
        seen[at] = true;
        scores[at] = scores[at] < 0 ? scores[at] * s.repetition : scores[at] / s.repetition;
    }
}

// The official sampler can fall silent and stay so. After half a second the model has to speak or end.
void limit_pause(std::vector<float>& scores, const Ids& history, const SamplingSettings& s) {
    const auto recent = history.end() - std::min(history.size(), size_t(2 * s.pause));
    if (s.pause == 0 || std::count_if(recent, history.end(), is_quiet) < s.pause)
        return;
    for (size_t i = 0; i < scores.size(); i++)
        if (is_quiet(first_output + int(i)))
            scores[i] = excluded;
}

void exclude_below(std::vector<float>& scores, float cutoff) {
    for (auto& score : scores)
        if (score < cutoff)
            score = excluded;
}

void keep_top_k(std::vector<float>& scores, int k) {
    if (k <= 0 || size_t(k) >= scores.size())
        return;
    auto sorted = scores;
    std::nth_element(sorted.begin(), sorted.begin() + k - 1, sorted.end(), std::greater<float>());
    exclude_below(scores, sorted[k - 1]);
}

void keep_top_p(std::vector<float>& scores, float p) {
    if (p >= 1)
        return;
    std::vector<size_t> order;
    for (size_t i = 0; i < scores.size(); i++)
        if (std::isfinite(scores[i]))
            order.push_back(i);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return scores[a] < scores[b]; });
    const float peak = scores[order.back()];
    double sum = 0, below = 0;
    for (float score : scores)
        sum += std::exp(double(score - peak));
    for (size_t i = 0; i + 1 < order.size(); i++) {
        auto& score = scores[order[i]];
        below += std::exp(double(score - peak)) / sum;
        if (below <= 1.0 - p)
            score = excluded;
    }
}

} // namespace

void filter_scores(std::vector<float>& scores, const Ids& history, const SamplingSettings& s) {
    limit_pause(scores, history, s);
    penalize_run(scores, history, s);
    penalize_repetition(scores, history, s);
    for (auto& score : scores)
        score /= s.temperature;
    keep_top_k(scores, s.top_k);
    keep_top_p(scores, s.top_p);
    if (s.min_p > 0)
        exclude_below(scores, *std::max_element(scores.begin(), scores.end()) + std::log(s.min_p));
}

int pick(const std::vector<float>& scores, std::mt19937& rng, bool greedy) {
    const auto best = std::max_element(scores.begin(), scores.end());
    if (greedy)
        return best - scores.begin();
    std::vector<double> weights;
    std::vector<int> candidates;
    for (size_t i = 0; i < scores.size(); i++)
        if (std::isfinite(scores[i])) {
            candidates.push_back(i);
            weights.push_back(std::exp(double(scores[i] - *best)));
        }
    if (candidates.empty())
        throw std::runtime_error("no finite sampling candidates");
    return candidates[std::discrete_distribution<size_t>(weights.begin(), weights.end())(rng)];
}

} // namespace koneko
