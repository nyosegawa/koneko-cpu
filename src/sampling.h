#pragma once
#include "vocab.h"
#include <random>
#include <vector>

namespace koneko {

// The official "stable" settings, and `pause`: the most codes of silence among the last 2 * pause (0: no limit).
struct SamplingSettings {
    float temperature = 0.8f, top_p = 0.8f, min_p = 0, repetition = 1.1f, run_penalty = 1.3f;
    int top_k = 50, window = 50, grace = 10, pause = 12;
};

// Turns the output_size scores after `history` into those of the candidates; the others become -infinity.
void filter_scores(std::vector<float>& scores, const Ids& history, const SamplingSettings& settings = {});

// The index of the chosen score.
int pick(const std::vector<float>& scores, std::mt19937& rng, bool greedy);

} // namespace koneko
