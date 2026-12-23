#include "audio.h"
#include <cstring>

namespace koneko::audio {
namespace {
Matrix pad(const Matrix& x, int left, int right = 0) {
    Matrix y(x.n + left + right, x.c);
    std::copy(x.data.begin(), x.data.end(), y[left]);
    return y;
}

Matrix join(const Matrix& a, const Matrix& b) {
    Matrix y(a.n + b.n, b.c);
    std::copy(a.data.begin(), a.data.end(), y[0]);
    std::copy(b.data.begin(), b.data.end(), y[a.n]);
    return y;
}

Matrix cat(const Matrix& a, const Matrix& b) {
    Matrix x(a.n, a.c + b.c);
    for (int i = 0; i < x.n; i++) {
        std::copy_n(a[i], a.c, x[i]);
        std::copy_n(b[i], b.c, x[i] + a.c);
    }
    return x;
}

void mish(Matrix& x) {
    parallel_for(x.n, [&](int r) {
        for (int i = 0; i < x.c; i++) {
            auto& a = x[r][i];
            float z = 1 + std::exp(a);
            a *= 1 - 2 / (z * z + 1);
        }
    });
}
} // namespace

Matrix Decoder::encode_tokens(const std::vector<int>& ids) const {
    Matrix x(ids.size(), 512);
    auto table = reinterpret_cast<const uint16_t*>(w[2].values());
    for (int i = 0; i < x.n; i++) {
        if (ids[i] < 0 || ids[i] >= 6561)
            throw std::runtime_error("invalid speech code");
        for (int j = 0; j < 512; j++) {
            uint32_t bits = uint32_t(table[ids[i] * 512 + j]) << 16;
            std::memcpy(x[i] + j, &bits, 4);
        }
    }
    x = conv(x, 3);
    norm(x, 5);
    for (float& a : x.data)
        a *= std::sqrt(512.f);
    return x;
}

// The first convolution looks three tokens ahead. Its last three prompt rows change with the sentence.
// After the first attention, every row depends on the entire sentence.
void Decoder::prepare(const std::vector<int>& ids) {
    auto tokens = encode_tokens(ids);
    history = Matrix(2, 512);
    if (tokens.n <= 3) {
        boundary = std::move(tokens);
        return;
    }
    auto pre = conv(tokens, 7);
    pre.leaky(.01f);
    boundary = Matrix(3, 512);
    std::copy_n(tokens[pre.n], 3 * 512, boundary[0]);
    auto padded = pad(pre, 2);
    std::copy_n(padded[pre.n], 2 * 512, history[0]);
    prefix = conv(padded, 9);
    for (size_t i = 0; i < prefix.data.size(); i++)
        prefix.data[i] += tokens.data[i];
    auto a = prefix;
    norm(a, 11, 1e-12f);
    prompt_q = conv(a, 13);
    prompt_k = conv(a, 15);
    prompt_v = conv(a, 17);
}

Matrix Decoder::encode(const std::vector<int>& ids) const {
    auto x = join(boundary, encode_tokens(ids));
    auto pre = conv(pad(x, 0, 3), 7);
    pre.leaky(.01f);
    x.add(conv(join(history, pre), 9));
    for (int stage = 0; stage < 2; stage++) {
        if (stage) {
            Matrix up(2 * x.n, x.c);
            for (int i = 0; i < up.n; i++)
                std::copy_n(x[i / 2], x.c, up[i]);
            x = conv(conv(pad(up, 4), 125), 127);
            norm(x, 129);
            for (auto& a : x.data)
                a *= std::sqrt(512.f);
        }
        int length = x.n + (stage ? 0 : prefix.n);
        Matrix positions(2 * length - 1, 512);
        for (int j = 0; j < 512; j += 2) {
            float freq = std::exp(j * (-std::log(10000.f) / 512));
            for (int i = 0; i < positions.n; i++) {
                float angle = (length - 1 - i) * freq;
                positions[i][j] = std::sin(angle);
                positions[i][j + 1] = std::cos(angle);
            }
        }
        for (int layer = 0; layer < (stage ? 4 : 6); layer++) {
            int id = (stage ? 131 : 11) + 19 * layer;
            int out = id + 11;
            auto a = x;
            norm(a, id, 1e-12f);
            auto q = conv(a, id + 2), k = conv(a, id + 4), v = conv(a, id + 6);
            if (!stage && !layer && prefix.n) {
                x = join(prefix, x);
                q = join(prompt_q, q);
                k = join(prompt_k, k);
                v = join(prompt_v, v);
            }
            auto pos = conv(positions, id + 8, 0, 1, 1, false, false);
            x.add(conv(attention(q, k, v, &pos, w[id + 9].vector(512), w[id + 10].vector(512)), out));
            a = x;
            norm(a, out + 2, 1e-12f);
            auto hidden = conv(a, out + 4);
            for (float& f : hidden.data)
                f /= 1 + std::exp(-f);
            x.add(conv(hidden, out + 6));
        }
        if (!stage)
            trace("xs0", x);
    }
    norm(x, 207);
    auto h = conv(x, 209);
    trace("h", h);
    return h;
}

Matrix Decoder::estimate(const Matrix& h, const Matrix& z, int time) const {
    Matrix x(h.n, 320), skip;
    for (int t = 0; t < h.n; t++) {
        for (int j = 0; j < 80; j++)
            x[t][j] = z[t][j];
        std::copy_n(h[t], 80, x[t] + 80);
        std::copy_n(speaker[0], 80, x[t] + 160);
        if (t < features.n)
            std::copy_n(features[t], 80, x[t] + 240);
    }
    for (int block = 0; block < 14; block++) {
        int start = 211 + 63 * block + (block ? 2 : 0);
        if (block == 13)
            x = cat(x, skip);
        auto a = conv(pad(x, 2), start);
        norm(a, start + 2);
        mish(a);
        auto offset = w[start + 4].vector(3 * a.c) + time * a.c;
        for (int i = 0; i < a.n; i++)
            for (int j = 0; j < a.c; j++)
                a[i][j] += offset[j];
        a = conv(pad(a, 2), start + 5);
        norm(a, start + 7);
        mish(a);
        a.add(conv(x, start + 9));
        x = std::move(a);
        for (int layer = 0; layer < 4; layer++) {
            int id = start + 11 + layer * 13;
            int qid = id + 2;
            auto hidden = x;
            norm(hidden, id);
            auto q = conv(hidden, qid, 0, 1, 1, false, false);
            auto k = conv(hidden, qid + 1, 0, 1, 1, false, false);
            auto v = conv(hidden, qid + 2, 0, 1, 1, false, false);
            x.add(conv(attention(q, k, v), qid + 3));
            hidden = x;
            norm(hidden, qid + 5);
            hidden = conv(hidden, qid + 7);
            parallel_for(hidden.n, [&](int i) {
                if (auto gelu = audio_kernels().gelu)
                    return gelu(hidden[i], hidden.c);
                for (int j = 0; j < hidden.c; j++) {
                    float& f = hidden[i][j];
                    f *= .5f * (1 + std::erf(f * .7071067811865475f));
                }
            });
            x.add(conv(hidden, qid + 9));
        }
        trace("time" + std::to_string(time) + "-block" + std::to_string(block), x);
        if (!block) {
            skip = x;
            x = conv(pad(x, 2), 274);
        }
    }
    x = conv(pad(x, 2), 1095);
    x = conv(pad(x, 2), 1097);
    norm(x, 1099);
    mish(x);
    return conv(x, 1101);
}

Matrix Decoder::flow(const Matrix& h) {
    auto noise = random(h.n * 80);
    Matrix z(h.n, 80);
    for (int t = 0; t < h.n; t++)
        for (int j = 0; j < 80; j++)
            z[t][j] = noise[j * h.n + t];
    for (int step = 0; step < steps; step++) {
        // The converter stores offsets for (0,1), (0,0.5), (0.5,1), in that order.
        auto dx = estimate(h, z, steps - 1 + step);
        for (size_t i = 0; i < z.data.size(); i++)
            z.data[i] += dx.data[i] / steps;
    }
    Matrix mel(h.n - features.n, 80);
    std::copy(z[features.n], z[h.n], mel[0]);
    trace("input445", mel);
    return mel;
}
} // namespace koneko::audio
