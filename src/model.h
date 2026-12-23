#pragma once
#include "kv-cache.h"
#include "linear.h"
#include <fstream>
#include <string>
#include <vector>

namespace koneko {

// One token to run: its place in the sentence, whose keys and values go to `cache`.
struct Row {
    KvCache* cache;
    int index;
    int token;
};

struct Layer {
    Linear q, k, v, o, gate, up, down;
    const float *attention_norm, *q_norm, *k_norm, *ff_norm;
    Layer(const Gguf&, const std::string& prefix);
};

// Wall time by kind of work. A parallel region that mixes kinds is divided by the time its threads spent in each.
struct Timing {
    double matrix = 0, attention = 0, other = 0, logits = 0;
};

class Model {
  public:
    static constexpr int width = 2048, ff_width = 6144, kv_width = 1024;
    static constexpr int depth = KvCache::layers, kv_heads = KvCache::heads, head_width = KvCache::head_width;
    static constexpr int query_heads = 16;
    static constexpr int most_rows = 96; // for one run() of a long prompt

    explicit Model(const Gguf&, int packed = -1);

    // Runs the rows, which all continue `voice`, and returns the last hidden state of each. Rows of one cache are in
    // the order of their positions. `speaker` replaces the embedding of the first row.
    const float* run(const KvCache& voice, const std::vector<Row>& rows, const float* speaker = nullptr);
    // output_size scores for each of `rows` hidden states.
    std::vector<float> logits(const float* hidden, int rows = 1);

    void release_pages() const;
    Timing timing;

  private:
    struct Rotation;
    void embed(const std::vector<Row>& rows, const float* speaker);
    void normalize(const float* weight, int rows);
    void attend(int layer, const KvCache& voice, const std::vector<Row>& rows, const std::vector<Rotation>& rotations);
    void feed_forward(int layer, int rows);
    void add_residual(int rows);
    void trace(int rows, bool speaker);

    const uint16_t* embedding_;
    const float* final_norm_;
    std::vector<Layer> layers_;
    std::vector<float> x_, out_, q_, k_, v_, gate_, up_;
    std::vector<Input> normalized_, attended_, activated_;
    std::ofstream trace_;
};

} // namespace koneko
