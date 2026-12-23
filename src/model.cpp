#include "model.h"
#include "clock.h"
#include "half.h"
#include "parallel.h"
#include "vocab.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <stdexcept>

namespace koneko {
namespace {

const float* norm_weight(const Gguf& file, const std::string& name, int n) {
    const auto& t = file.tensor(name + ".weight");
    if (t.ne != std::vector<int64_t>{n})
        throw std::runtime_error("bad norm " + name);
    return t.f32();
}

// Sixteen partial sums in double, so that the result does not depend on how the loop is vectorized.
double sum_of_squares(const float* x, int n) {
    double s[16] = {};
    for (int j = 0; j < n; j += 16)
        for (int i = 0; i < 16; i++) {
            float p = x[j + i] * x[j + i];
            s[i] += p;
        }
    for (int w = 8; w; w /= 2)
        for (int i = 0; i < w; i++)
            s[i] += s[i + w];
    return s[0];
}

void rms_norm(const float* x, const float* weight, float* y, int n) {
    const float inverse = 1 / std::sqrt(float(sum_of_squares(x, n) / n) + 1e-6f);
    for (int j = 0; j < n; j++)
        y[j] = (x[j] * inverse) * weight[j];
}

template <typename F> void each_row(int n, F&& fn) {
    if (n >= 8)
        return parallel_for(n, fn);
    for (int r = 0; r < n; r++)
        fn(r);
}

enum Work { matrix, attention, other };

// Thread time of one parallel region by kind of work.
class Split {
  public:
    void add(Work kind, double seconds) { ns_[kind].fetch_add(int64_t(seconds * 1e9), std::memory_order_relaxed); }

    void share(double wall, Timing& timing) const {
        const double sum = double(ns_[matrix]) + ns_[attention] + ns_[other];
        if (!sum)
            return;
        timing.matrix += wall * ns_[matrix] / sum;
        timing.attention += wall * ns_[attention] / sum;
    }

  private:
    std::atomic<int64_t> ns_[3] = {};
};

template <typename F> void region(int items, Timing& timing, F&& task) {
    Split split;
    const double start = now();
    parallel_for(items, [&](int i) { task(i, split); });
    split.share(now() - start, timing);
}

} // namespace

struct Model::Rotation {
    static constexpr int half = head_width / 2;
    float c[half], s[half];

    explicit Rotation(int position) {
        float angle = position;
        const float ratio = std::pow(1e6f, -2.f / head_width);
        for (int j = 0; j < half; j++) {
            c[j] = std::cos(angle);
            s[j] = std::sin(angle);
            angle *= ratio;
        }
    }

    void apply(float* x) const {
        for (int j = 0; j < half; j++) {
            const float a = x[j], b = x[j + half];
            x[j] = a * c[j] - b * s[j];
            x[j + half] = a * s[j] + b * c[j];
        }
    }
};

Layer::Layer(const Gguf& file, const std::string& p)
    : q(file.tensor(p + "attn_q.weight"), Model::width, Model::width),
      k(file.tensor(p + "attn_k.weight"), Model::width, Model::kv_width),
      v(file.tensor(p + "attn_v.weight"), Model::width, Model::kv_width),
      o(file.tensor(p + "attn_output.weight"), Model::width, Model::width),
      gate(file.tensor(p + "ffn_gate.weight"), Model::width, Model::ff_width),
      up(file.tensor(p + "ffn_up.weight"), Model::width, Model::ff_width),
      down(file.tensor(p + "ffn_down.weight"), Model::ff_width, Model::width),
      attention_norm(norm_weight(file, p + "attn_norm", Model::width)),
      q_norm(norm_weight(file, p + "attn_q_norm", Model::head_width)),
      k_norm(norm_weight(file, p + "attn_k_norm", Model::head_width)),
      ff_norm(norm_weight(file, p + "ffn_norm", Model::width)) {}

Model::Model(const Gguf& file, int packed) {
    const auto& t = file.tensor("token_embd.weight");
    if (t.ne != std::vector<int64_t>{width, vocab_size} || file.str("general.architecture") != "qwen3" ||
        file.u64("qwen3.block_count") != depth || file.u64("qwen3.attention.head_count") != query_heads ||
        file.u64("qwen3.attention.head_count_kv") != kv_heads || file.f64("qwen3.rope.freq_base") != 1e6 ||
        float(file.f64("qwen3.attention.layer_norm_rms_epsilon")) != 1e-6f)
        throw std::runtime_error("unsupported architecture");
    embedding_ = t.f16();
    file.read_rows_only(t);
    final_norm_ = norm_weight(file, "output_norm", width);
    layers_.reserve(depth);
    for (int l = 0; l < depth; l++) {
        layers_.emplace_back(file, "blk." + std::to_string(l) + ".");
        auto& a = layers_.back();
        if (packed >= 0)
            for (auto m : {&a.q, &a.k, &a.v, &a.o, &a.gate, &a.up, &a.down})
                m->map(packed);
    }
    if (const char* path = std::getenv("KONEKO_LAYERS")) {
        trace_.exceptions(std::ios::badbit | std::ios::failbit);
        trace_.open(path, std::ios::binary);
    }
}

void Model::release_pages() const {
    for (auto& a : layers_)
        for (auto m : {&a.q, &a.k, &a.v, &a.o, &a.gate, &a.up, &a.down})
            m->release_pages();
}

const float* Model::run(const KvCache& voice, const std::vector<Row>& rows, const float* speaker) {
    const int n = rows.size();
    const double start = now(), before = timing.matrix + timing.attention;
    x_.resize(n * width), out_.resize(n * width);
    q_.resize(n * width), k_.resize(n * kv_width), v_.resize(n * kv_width);
    gate_.resize(n * ff_width), up_.resize(n * ff_width);
    normalized_.resize(n * width / input_width), attended_.resize(n * width / input_width);
    activated_.resize(n * ff_width / input_width);

    embed(rows, speaker);
    std::vector<Rotation> rotations;
    for (auto& row : rows)
        rotations.emplace_back(voice.size() + row.index);
    for (int l = 0; l < depth; l++) {
        attend(l, voice, rows, rotations);
        feed_forward(l, n);
        if (trace_.is_open())
            trace(n, speaker);
    }
    timing.other += now() - start - (timing.matrix + timing.attention - before);
    return x_.data();
}

void Model::embed(const std::vector<Row>& rows, const float* speaker) {
    for (size_t r = 0; r < rows.size(); r++) {
        const int token = rows[r].token;
        if (token < 0 || token >= vocab_size)
            throw std::runtime_error("invalid token");
        if (r == 0 && speaker)
            std::copy_n(speaker, width, x_.data());
        else
            for (int i = 0; i < width; i++)
                x_[r * width + i] = f16_to_f32(embedding_[size_t(token) * width + i]);
    }
}

void Model::normalize(const float* weight, int rows) {
    each_row(rows, [&](int r) {
        float* y = out_.data() + r * width;
        rms_norm(x_.data() + r * width, weight, y, width);
        kernels().quantize(y, normalized_.data() + r * (width / input_width), width);
    });
}

void Model::attend(int layer, const KvCache& voice, const std::vector<Row>& rows,
                   const std::vector<Rotation>& rotations) {
    const auto& impl = kernels();
    const auto& weights = layers_[layer];
    const int n = rows.size();
    constexpr int pair = 2 * head_width; // the two query heads that share a key/value head
    normalize(weights.attention_norm, n);
    // One task per key/value head: its rows of Q, K and V, then the attention of its two query heads. A row sees the
    // voice, which every sentence shares, followed by its own sentence up to itself.
    region(kv_heads, timing, [&](int g, Split& split) {
        const double start = now();
        weights.q.rows(normalized_.data(), n, q_.data(), g * (pair / tile_rows), pair / tile_rows);
        weights.k.rows(normalized_.data(), n, k_.data(), g * (head_width / tile_rows), head_width / tile_rows);
        weights.v.rows(normalized_.data(), n, v_.data(), g * (head_width / tile_rows), head_width / tile_rows);
        const double multiplied = now();
        for (int r = 0; r < n; r++) {
            float* q = q_.data() + r * width + g * pair;
            for (float* head : {q, q + head_width}) {
                rms_norm(head, weights.q_norm, head, head_width);
                rotations[r].apply(head);
            }
            float* k = k_.data() + r * kv_width + g * head_width;
            rms_norm(k, weights.k_norm, k, head_width);
            rotations[r].apply(k);
            const auto& own = *rows[r].cache;
            const int at = rows[r].index * head_width;
            impl.halve(k, own.key(layer, g) + at, head_width);
            impl.halve(v_.data() + r * kv_width + g * head_width, own.value(layer, g) + at, head_width);
        }
        thread_local std::vector<float> scratch;
        for (int r = 0; r < n; r++) {
            const auto& own = *rows[r].cache;
            const int seen = rows[r].index + 1;
            scratch.resize(std::max(scratch.size(), size_t(2 * (voice.size() + seen) + 64)));
            float* y = out_.data() + r * width + g * pair;
            impl.attend(voice.key(layer, g), voice.value(layer, g), voice.size(), own.key(layer, g),
                        own.value(layer, g), seen, q_.data() + r * width + g * pair, y, scratch.data());
            impl.quantize(y, attended_.data() + (r * width + g * pair) / input_width, pair);
        }
        split.add(matrix, multiplied - start);
        split.add(attention, now() - multiplied);
    });
    region(width / tile_rows, timing, [&](int g, Split& split) {
        const double start = now();
        weights.o.rows(attended_.data(), n, out_.data(), g, 1);
        split.add(matrix, now() - start);
    });
    add_residual(n);
}

void Model::feed_forward(int layer, int rows) {
    const auto& impl = kernels();
    const auto& weights = layers_[layer];
    constexpr int part = 256; // the kernels quantize this many values together
    normalize(weights.ff_norm, rows);
    region(ff_width / part, timing, [&](int t, Split& split) {
        const double start = now();
        weights.gate.rows(normalized_.data(), rows, gate_.data(), t * (part / tile_rows), part / tile_rows);
        weights.up.rows(normalized_.data(), rows, up_.data(), t * (part / tile_rows), part / tile_rows);
        const double multiplied = now();
        for (int r = 0; r < rows; r++) {
            const int at = r * ff_width + t * part;
            impl.swish(gate_.data() + at, up_.data() + at, part);
            impl.quantize(gate_.data() + at, activated_.data() + at / input_width, part);
        }
        split.add(matrix, multiplied - start);
        split.add(other, now() - multiplied);
    });
    region(width / tile_rows, timing, [&](int g, Split& split) {
        const double start = now();
        weights.down.rows(activated_.data(), rows, out_.data(), g, 1);
        split.add(matrix, now() - start);
    });
    add_residual(rows);
}

void Model::add_residual(int rows) {
    for (int i = 0; i < rows * width; i++)
        x_[i] += out_[i];
}

// For tests/layers.py: the speaker's state, when it is in the batch, and the last row's.
void Model::trace(int rows, bool speaker) {
    if (speaker)
        trace_.write((const char*)x_.data(), width * sizeof(float));
    trace_.write((const char*)(x_.data() + (rows - 1) * width), width * sizeof(float));
}

std::vector<float> Model::logits(const float* hidden, int rows) {
    const double start = now();
    std::vector<float> x(rows * width), y(rows * output_size);
    uint16_t half[width];
    for (int r = 0; r < rows; r++) {
        float* state = x.data() + r * width;
        rms_norm(hidden + r * width, final_norm_, state, width);
        kernels().halve(state, half, width);
        for (int i = 0; i < width; i++)
            state[i] = f16_to_f32(half[i]);
    }
    const auto dot = kernels().dot;
    constexpr int part = 16;
    // An embedding row stays in the cache for the other sentences.
    parallel_for((output_size + part - 1) / part, [&](int i) {
        for (int j = i * part; j < std::min((i + 1) * part, output_size); j++)
            for (int r = 0; r < rows; r++)
                y[r * output_size + j] =
                    dot(embedding_ + size_t(first_output + j) * width, x.data() + r * width, width);
    });
    for (float score : y)
        if (!std::isfinite(score))
            throw std::runtime_error("non-finite logits");
    timing.logits += now() - start;
    return y;
}

} // namespace koneko
