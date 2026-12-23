#pragma once
#include "kv-cache.h"
#include "model.h"
#include "vocab.h"
#include <string>
#include <vector>

namespace koneko {

struct Sentence {
    int limit = 0; // zero disables recovery
    Ids prompt;    // what follows the voice
    Ids forced;    // with Settings::forced, the history to replay instead of sampling
};

struct Settings {
    int seed = 1, max_tokens = 1000;
    bool greedy = false, forced = false, keep_logits = false;
    bool tune = false; // let the thread count fall while that is no slower
    bool guess = true; // run a repeated token one pass ahead
};

struct Speech {
    Ids generated; // with the markers
    Ids codes;     // for the audio decoder, from 0
    bool ended = false;
    Ids discarded; // lengths of rejected attempts
    std::vector<std::string> reasons;
    int seed = 0;
    std::string failure;
    std::vector<std::vector<float>> logits; // with Settings::keep_logits, one row a token
};

struct Stats {
    int passes = 0, guessed = 0, accepted = 0;
    double prefill = 0, decode = 0, sampling = 0; // seconds
};

// Generates all sentences together, each pass over the weights moving every unfinished one forward. A sentence's
// result does not depend on the others or on the thread count. Leaves the model's timing covering the decode alone.
std::vector<Speech> generate(Model& model, const KvCache& voice, const std::vector<Sentence>& sentences,
                             const Settings& settings, Stats& stats);

} // namespace koneko
