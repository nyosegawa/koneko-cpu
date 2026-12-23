#include "audio.h"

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
    Matrix x(ids.size(), 368);
    auto table = w[3].vector(6561 * 368);
    for (int i = 0; i < x.n; i++) {
        if (ids[i] < 0 || ids[i] >= 6561)
            throw std::runtime_error("invalid speech code");
        std::copy_n(table + ids[i] * 368, 368, x[i]);
    }
    x = project(std::move(x), 5);
    norm(x, 7);
    for (float& a : x.data)
        a *= w[9].vector(1)[0];
    return x;
}

// The first convolution looks three tokens ahead. Its last three prompt rows change with the sentence.
// After the first attention, every row depends on the entire sentence.
void Decoder::prepare(const std::vector<int>& ids) {
    auto tokens = encode_tokens(ids);
    history = Matrix(2, 368);
    if (tokens.n <= 3) {
        boundary = std::move(tokens);
        return;
    }
    auto pre = project(tokens, 13);
    pre.leaky(.01f);
    boundary = Matrix(3, 368);
    std::copy_n(tokens[pre.n], 3 * 368, boundary[0]);
    auto padded = pad(pre, 2);
    std::copy_n(padded[pre.n], 2 * 368, history[0]);
    prefix = project(std::move(padded), 15);
    for (size_t i = 0; i < prefix.data.size(); i++)
        prefix.data[i] += tokens.data[i];
    auto a = prefix;
    norm(a, 17, 1e-12f);
    a.quantize();
    prompt_q = conv(a, 19);
    prompt_k = conv(a, 21);
    prompt_v = conv(a, 23);
}

Matrix Decoder::encode(const std::vector<int>& ids) const {
    auto x = join(boundary, encode_tokens(ids));
    auto pre = project(pad(x, 0, 3), 13);
    pre.leaky(.01f);
    x.add(project(join(history, pre), 15));
    for (int stage = 0; stage < 2; stage++) {
        if (stage) {
            Matrix up(2 * x.n, x.c);
            for (int i = 0; i < up.n; i++)
                std::copy_n(x[i / 2], x.c, up[i]);
            x = project(project(pad(up, 4), 134), 136);
            norm(x, 138);
            for (auto& a : x.data)
                a *= w[9].vector(1)[0];
        }
        int length = x.n + (stage ? 0 : prefix.n);
        Matrix positions(2 * length - 1, 368);
        auto table = w[12].vector(9999 * 368);
        std::copy_n(table + (5000 - length) * 368, positions.data.size(), positions[0]);
        positions.quantize();
        for (int layer = 0; layer < (stage ? 4 : 6); layer++) {
            int id = stage ? 140 + 19 * layer : layer ? 39 + 19 * (layer - 1) : 17;
            int out = layer || stage ? id + 11 : 30;
            auto a = x;
            norm(a, id, 1e-12f);
            a.quantize();
            auto q = conv(a, id + 2), k = conv(a, id + 4), v = conv(a, id + 6);
            if (!stage && !layer && prefix.n) {
                x = join(prefix, x);
                q = join(prompt_q, q);
                k = join(prompt_k, k);
                v = join(prompt_v, v);
            }
            auto pos = conv(positions, id + 8, 0, 1, 1, false, false);
            x.add(project(attention(q, k, v, &pos, w[id + 9].vector(368), w[id + 10].vector(368)), out));
            a = x;
            norm(a, out + 2, 1e-12f);
            auto hidden = project(std::move(a), out + 4);
            for (float& f : hidden.data)
                f /= 1 + std::exp(-f);
            x.add(project(std::move(hidden), out + 6));
        }
        if (!stage)
            trace("xs0", x);
    }
    norm(x, 216);
    auto h = project(std::move(x), 218);
    trace("h", h);
    return h;
}

Matrix Decoder::flow(const Matrix& h) {
    auto z = random(h.n * 80);
    Matrix x(h.n, 320), skip;
    for (int t = 0; t < h.n; t++) {
        for (int j = 0; j < 80; j++)
            x[t][j] = z[j * h.n + t];
        std::copy_n(h[t], 80, x[t] + 80);
        std::copy_n(speaker[0], 80, x[t] + 160);
        if (t < features.n)
            std::copy_n(features[t], 80, x[t] + 240);
    }
    for (int block = 0; block < 14; block++) {
        int start = block ? 287 + 63 * (block - 1) : 220;
        if (block == 13)
            x = cat(x, skip);
        auto a = project(pad(x, 2), start);
        norm(a, start + 2);
        mish(a);
        auto offset = w[start + 4].vector(a.c);
        for (int i = 0; i < a.n; i++)
            for (int j = 0; j < a.c; j++)
                a[i][j] += offset[j];
        a = project(pad(a, 2), start + 5);
        norm(a, start + 7);
        mish(a);
        a.add(project(std::move(x), start + 9));
        x = std::move(a);
        for (int layer = 0; layer < 4; layer++) {
            int id = start + 11 + layer * 13;
            if (!block)
                id += layer ? 2 : 1;
            int qid = id + 2 + (!block && !layer);
            auto hidden = x;
            norm(hidden, id);
            hidden.quantize();
            auto q = conv(hidden, qid, 0, 1, 1, false, false);
            auto k = conv(hidden, qid + 1, 0, 1, 1, false, false);
            auto v = conv(hidden, qid + 2, 0, 1, 1, false, false);
            x.add(project(attention(q, k, v), qid + 3));
            hidden = x;
            norm(hidden, qid + 5);
            hidden = project(std::move(hidden), qid + 7);
            parallel_for(hidden.n, [&](int i) {
                if (auto gelu = audio_kernels().gelu)
                    return gelu(hidden[i], hidden.c);
                for (int j = 0; j < hidden.c; j++) {
                    float& f = hidden[i][j];
                    f *= .5f * (1 + std::erf(f * .7071067811865475f));
                }
            });
            x.add(project(std::move(hidden), qid + 9));
        }
        trace("x" + std::to_string(!block ? 65 : block == 13 ? 343 : 89 + (block - 1) * 21), x);
        if (!block) {
            skip = x;
            x = project(pad(x, 2), 285);
        }
    }
    x = project(pad(x, 2), 1106);
    x = project(pad(x, 2), 1108);
    norm(x, 1110);
    mish(x);
    auto dx = conv(x, 1112);
    Matrix mel(h.n - features.n, 80);
    for (int t = features.n; t < h.n; t++)
        for (int j = 0; j < 80; j++)
            mel[t - features.n][j] = z[j * h.n + t] + dx[t][j];
    trace("input445", mel);
    return mel;
}
} // namespace koneko::audio
