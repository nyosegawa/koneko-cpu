#include "generate.h"
#include "clock.h"
#include "parallel.h"
#include "sampling.h"
#include "tuner.h"
#include <algorithm>
#include <random>
#include <stdexcept>
#include <utility>

namespace koneko {
namespace {

using Scores = std::vector<float>;
constexpr int stopped = -1, none = -1;

struct State {
    const Sentence* sentence;
    Speech speech;
    KvCache cache;
    std::mt19937 rng;
    Scores initial;
    Scores scores; // of the next token
    Scores ahead;  // of the token after `guess`, when the last pass ran it
    int position = 0, guess = none;
};

class Generation {
  public:
    Generation(Model& model, const KvCache& voice, const Settings& settings, Stats& stats)
        : model_(model), voice_(voice), settings_(settings), stats_(stats), tuner_(threads()) {}

    void prefill(const std::vector<Sentence>& sentences);
    void decode();
    std::vector<Speech> finish();

  private:
    int next_token(State& s, Scores scores);
    bool repeats(const Speech& speech) const;
    void queue(State& s);
    void run_pass();

    Model& model_;
    const KvCache& voice_;
    const Settings& settings_;
    Stats& stats_;
    Tuner tuner_;
    std::vector<State> states_;
    std::vector<Row> rows_;
    std::vector<Scores*> targets_; // where each row's scores go
};

void Generation::prefill(const std::vector<Sentence>& sentences) {
    states_.resize(sentences.size());
    std::vector<Scores*> last; // set for the last row of each prompt
    for (size_t i = 0; i < sentences.size(); i++) {
        auto& s = states_[i];
        const auto& prompt = sentences[i].prompt;
        if (prompt.empty())
            throw std::runtime_error("empty sentence");
        s.sentence = &sentences[i];
        s.speech.seed = settings_.seed;
        s.rng.seed(settings_.seed);
        const size_t expected = settings_.forced ? sentences[i].forced.size() : std::min(settings_.max_tokens, 192);
        s.cache.resize(prompt.size() + expected);
        for (int id : prompt) {
            rows_.push_back({&s.cache, s.position++, id});
            last.push_back(nullptr);
        }
        last.back() = &s.scores;
    }
    for (size_t begin = 0; begin < rows_.size(); begin += Model::most_rows) {
        const size_t end = std::min(begin + Model::most_rows, rows_.size());
        const float* hidden = model_.run(voice_, {rows_.begin() + begin, rows_.begin() + end});
        for (size_t r = begin; r < end; r++)
            if (last[r])
                *last[r] = model_.logits(hidden + (r - begin) * Model::width);
    }
    for (auto& s : states_)
        if (s.sentence->limit)
            s.initial = s.scores;
}

// An opening can be quiet. After speech starts, allow even a long pause between clauses.
std::string reject(const Speech& speech, int limit) {
    const auto& x = speech.codes;
    const int n = x.size();
    auto hushed = [&](int length) {
        int silent = 0, quiet = 0;
        for (auto i = x.end() - length; i != x.end(); ++i) {
            silent += *i == silence - first_speech;
            quiet += is_quiet(*i + first_speech);
        }
        return silent * 10 >= length * 7 && quiet * 5 >= length * 4;
    };
    if ((n == 64 && hushed(n)) || (speech.ended && (n == 0 || hushed(n))) || (n >= 100 && hushed(100)))
        return "silence";
    if (!speech.ended && int(speech.generated.size()) >= limit)
        return "length";
    return {};
}

// Appends the token that follows and returns it, or `stopped` when the sentence needs no further pass.
int Generation::next_token(State& s, Scores scores) {
    auto& speech = s.speech;
    if (settings_.keep_logits)
        speech.logits.push_back(scores);
    const auto& forced = s.sentence->forced;
    if (settings_.forced && speech.generated.size() == forced.size())
        return stopped;
    int id;
    if (settings_.forced) {
        id = forced[speech.generated.size()];
    } else {
        filter_scores(scores, speech.generated);
        id = first_output + pick(scores, s.rng, settings_.greedy);
    }
    speech.generated.push_back(id);
    if (is_speech(id))
        speech.codes.push_back(id - first_speech);
    if (settings_.forced)
        return id;
    speech.ended = is_end(id);
    if (s.sentence->limit) {
        speech.failure = reject(speech, s.sentence->limit);
        if (!speech.failure.empty())
            return stopped;
    }
    return speech.ended || int(speech.generated.size()) == settings_.max_tokens ? stopped : id;
}

// A speech token that has just repeated mostly repeats again: 85% of the time on 16 generated sentences.
bool Generation::repeats(const Speech& speech) const {
    const auto& ids = speech.generated;
    const size_t n = ids.size();
    return settings_.guess && !settings_.forced && n >= 2 && ids[n - 2] == ids[n - 1] && is_speech(ids[n - 1]) &&
           int(n) + 1 < settings_.max_tokens;
}

void Generation::queue(State& s) {
    int id = next_token(s, std::exchange(s.scores, {}));
    if (id != stopped && id == s.guess) { // the last pass already ran this token
        stats_.accepted++;
        s.position++;
        id = next_token(s, std::exchange(s.ahead, {}));
    }
    s.guess = none;
    auto& speech = s.speech;
    while (!speech.failure.empty() && speech.discarded.size() < 3) {
        speech.discarded.push_back(speech.generated.size());
        speech.reasons.push_back(speech.failure);
        speech.failure.clear();
        speech.generated.clear();
        speech.codes.clear();
        speech.logits.clear();
        speech.ended = false;
        speech.seed = (settings_.seed + 0x9e3779b9u * speech.discarded.size()) & 0x7fffffff;
        s.rng.seed(speech.seed);
        // The prompt's KV rows are immutable. Overwrite the rejected continuation in place.
        s.position = s.sentence->prompt.size();
        id = next_token(s, s.initial);
    }
    if (id == stopped)
        return;
    const bool again = repeats(s.speech);
    const int needed = s.position + 1 + again;
    if (needed > s.cache.size())
        s.cache.grow(2 * needed, s.position);
    rows_.push_back({&s.cache, s.position++, id});
    targets_.push_back(&s.scores);
    if (again) {
        // Its scores are those of the pass that would have followed, so the result does not change. The next pass
        // overwrites the cache position of a wrong guess.
        stats_.guessed++;
        s.guess = id;
        rows_.push_back({&s.cache, s.position, id});
        targets_.push_back(&s.ahead);
    }
}

void Generation::run_pass() {
    if (settings_.tune && tuner_.threads() != threads())
        set_threads(tuner_.threads());
    const double start = now();
    const auto scores = model_.logits(model_.run(voice_, rows_), rows_.size());
    const bool guessing = std::any_of(states_.begin(), states_.end(), [](const State& s) { return s.guess != none; });
    if (settings_.tune && !guessing) // a pass with a guess takes longer and does not compare
        tuner_.pass(now() - start, rows_.size());
    for (size_t r = 0; r < rows_.size(); r++)
        targets_[r]->assign(scores.begin() + r * output_size, scores.begin() + (r + 1) * output_size);
    stats_.passes++;
}

void Generation::decode() {
    for (;;) {
        const double start = now();
        rows_.clear();
        targets_.clear();
        for (auto& s : states_)
            if (!s.scores.empty())
                queue(s);
        stats_.sampling += now() - start;
        if (rows_.empty())
            return;
        run_pass();
    }
}

std::vector<Speech> Generation::finish() {
    std::vector<Speech> out;
    for (auto& s : states_)
        out.push_back(std::move(s.speech));
    return out;
}

} // namespace

std::vector<Speech> generate(Model& model, const KvCache& voice, const std::vector<Sentence>& sentences,
                             const Settings& settings, Stats& stats) {
    Generation generation(model, voice, settings, stats);
    const double start = now();
    generation.prefill(sentences);
    const double prefilled = now();
    model.timing = {};
    generation.decode();
    stats.prefill = prefilled - start;
    stats.decode = now() - prefilled;
    return generation.finish();
}

} // namespace koneko
