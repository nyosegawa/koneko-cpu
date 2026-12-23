#include "ops.h"

namespace koneko::audio {
namespace {
// Panels for Q K^T, the relative positions, and softmax(Q K^T) V.
struct Panels {
    int width, cols;
    Floats w;
    const Ops* bf;

    Panels(const Matrix& x, int head, bool transpose, int heads, const Ops* bf)
        : width(transpose ? x.c / heads
                : bf      ? (x.n + 31) / 32 * 32
                          : x.n),
          cols(transpose ? x.n : x.c / heads), w(((cols + 31) / 32) * width * 32), bf(bf) {
        for (int i = 0; i < x.n; i++) {
            auto p = x[i] + head * x.c / heads;
            for (int j = 0; j < x.c / heads; j++) {
                int col = transpose ? i : j;
                w[(col / 32 * width + (transpose ? j : i)) * 32 + col % 32] = p[j];
            }
        }
        if (bf && !w.empty()) {
            bf->pack(w.data(), w.data(), w.size(), true);
            width /= 2;
        }
    }

    void apply(float* x, int rows, float* out, int stride) const {
        if (bf)
            bf->pack(x, x, rows * width * 2, false);
        auto product = bf ? bf->product : audio_kernels().product;
        for (int j = 0; j < cols; j += 32)
            product({x, w.data() + j * width, out + j, rows, std::min(32, cols - j), width, 1, width, 0, 0, stride});
    }
};
} // namespace

Matrix attention(const Matrix& q, const Matrix& k, const Matrix& v, const Matrix* pos, const float* u, const float* b,
                 int heads) {
    int d = q.c / heads, n = q.n;
    Matrix y(n, q.c);
    float scale = 1 / std::sqrt(float(d));
    const auto* bf = heads == 8 && d == 64 ? reduced() : nullptr;
    int stride = bf ? (n + 31) / 32 * 32 : n;
    parallel_for(heads, [&](int h) {
        Panels keys(k, h, true, heads, bf), values(v, h, false, heads, bf);
        Matrix empty(0, q.c);
        Panels relative(pos ? *pos : empty, h, true, heads, bf);
        Floats a(8 * d), scores(8 * stride), rel(pos ? 8 * pos->n : 0);
        for (int t = 0; t < n; t += 8) {
            int rows = std::min(n - t, 8);
            auto query = [&](const float* offset) {
                for (int i = 0; i < rows; i++)
                    for (int j = 0; j < d; j++) {
                        int c = h * d + j;
                        a[i * d + j] = q[t + i][c] + (offset ? offset[c] : 0);
                    }
            };
            query(u);
            keys.apply(a.data(), rows, scores.data(), stride);
            if (pos) {
                query(b);
                relative.apply(a.data(), rows, rel.data(), pos->n);
            }
            for (int i = 0; i < rows; i++) {
                float* s = scores.data() + i * stride;
                std::fill(s + n, s + stride, 0.f);
                if (pos)
                    for (int j = 0; j < n; j++)
                        s[j] += rel[i * pos->n + n - 1 - t - i + j];
                if (auto softmax = audio_kernels().softmax) {
                    softmax(s, n, scale);
                    continue;
                }
                float peak = *std::max_element(s, s + n);
                float sum = 0;
                for (int j = 0; j < n; j++) {
                    s[j] = std::exp((s[j] - peak) * scale);
                    sum += s[j];
                }
                float inv = 1 / sum;
                for (int j = 0; j < n; j++)
                    s[j] *= inv;
            }
            values.apply(scores.data(), rows, y[t] + h * d, q.c);
        }
    });
    return y;
}
} // namespace koneko::audio
