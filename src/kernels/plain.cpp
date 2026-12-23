#include "half.h"
#include "kernels.h"
#include <algorithm>
#include <cmath>

namespace koneko {
namespace {
void multiply(const Tile* w, const uint16_t* d, const Input* x, int blocks, int tiles, int batch, float* y,
              int stride) {
    for (int t = 0; t < batch; t++)
        for (int i = 0; i < 32 * tiles; i++) {
            float s = 0;
            for (int b = 0; b < blocks; b++) {
                auto& a = x[t * blocks + b];
                const int at = i / 32 * blocks + b;
                int sum = 0;
                auto bytes = reinterpret_cast<const int8_t*>(a.word);
                for (int j = 0; j < 128; j++)
                    sum += bytes[j] * (((w[at].bits[(j % 32) / 4][i % 32][j % 4] >> (2 * (j / 32))) & 3) - 1);
                s += sum * (a.scale * f16_to_f32(d[at * 32 + i % 32]));
            }
            y[t * stride + i] = s;
        }
}

float dot(const uint16_t* a, const float* b, int n) {
    float sum = 0;
    for (int i = 0; i < n; i++)
        sum += f16_to_f32(a[i]) * b[i];
    return sum;
}

void attend(const uint16_t* ka, const uint16_t* va, int na, const uint16_t* kb, const uint16_t* vb, int nb,
            const float* q, float* out, float* scores) {
    const int n = na + nb;
    auto key = [&](int j) { return j < na ? ka + j * 128 : kb + (j - na) * 128; };
    auto value = [&](int j) { return j < na ? va + j * 128 : vb + (j - na) * 128; };
    for (int h = 0; h < 2; h++, q += 128, out += 128) {
        float peak = -INFINITY, total = 0;
        for (int j = 0; j < n; j++) {
            scores[j] = dot(key(j), q, 128) * (1 / std::sqrt(128.f));
            peak = std::max(peak, scores[j]);
        }
        for (int j = 0; j < n; j++)
            total += scores[j] = std::exp(scores[j] - peak);
        std::fill_n(out, 128, 0.f);
        for (int j = 0; j < n; j++)
            for (int i = 0; i < 128; i++)
                out[i] += f16_to_f32(value(j)[i]) * (scores[j] / total);
    }
}

void quantize(const float* x, Input* out, int width) {
    for (int start = 0; start < width; start += 256) {
        float peak = 0;
        for (int j = start; j < start + 256; j++)
            if (std::abs(x[j]) > std::abs(peak))
                peak = x[j];
        float inv = peak ? -127.f / peak : 0;
        for (int g = 0; g < 2; g++) {
            auto& a = *out++;
            a.scale = peak ? 1 / inv : 0;
            auto bytes = reinterpret_cast<signed char*>(a.word);
            int sum = 0;
            for (int j = 0; j < 128; j++) {
                float v = std::nearbyint(inv * x[start + 128 * g + j]);
                bytes[j] = std::max(-127.f, std::min(127.f, v));
                sum += bytes[j];
            }
            a.correction = -sum;
        }
    }
}

void swish(float* gate, const float* up, int n) {
    for (int j = 0; j < n; j++)
        gate[j] = (gate[j] / (1.f + std::exp(-gate[j]))) * up[j];
}

void halve(const float* x, uint16_t* y, int n) {
    for (int j = 0; j < n; j++)
        y[j] = f32_to_f16(x[j]);
}
} // namespace

const Kernels& plain_kernels() {
    static const Kernels k{"plain", multiply, dot, attend, quantize, swish, halve};
    return k;
}
} // namespace koneko
