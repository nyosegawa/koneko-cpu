// Every kernel of the chosen set against values computed from its definition.
#include "half.h"
#include "linear.h"
#include "parallel.h"
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
using namespace koneko;

namespace {
std::mt19937 rng(123);

float uniform(float low, float high) {
    return low + (high - low) * (rng() >> 8) / float(1 << 24);
}

bool fail(const char* what, int at, double got, double expected) {
    std::cerr << kernels().name << " " << what << " at " << at << " got " << got << " expected " << expected << "\n";
    return false;
}

bool products() {
    const int m = 96, k = 512, n = 13;
    std::vector<uint8_t> raw(m * k / 256 * 68);
    for (int i = 0; i < m * k / 256; i++) {
        for (int j = 0; j < 64; j++)
            for (int l = 0; l < 4; l++)
                raw[i * 68 + j] |= (rng() % 3) << (2 * l);
        for (int g = 0; g < 2; g++) {
            auto d = f32_to_f16(float(rng() % 1000) / 10000);
            memcpy(&raw[i * 68 + 64 + g * 2], &d, 2);
        }
    }
    Linear w({"test", {k, m}, DType::TQ, raw.data(), raw.size()}, k, m);
    std::vector<float> x(k * n);
    for (auto& v : x)
        v = int(rng() % 255) - 127;
    std::fill(x.begin(), x.begin() + 256, 0.f);
    for (int i = 256; i < n * k; i += 256)
        x[i] = 127;
    std::vector<Input> a(n * k / 128);
    kernels().quantize(x.data(), a.data(), n * k);
    std::vector<float> y(m * n), expected(m * n);
    for (int t = 0; t < n; t++)
        for (int i = 0; i < m; i++) {
            float s = 0;
            for (int b = 0; b < k / 128; b++) {
                auto r = &raw[(i * (k / 256) + b / 2) * 68];
                int dot = 0;
                for (int j = 0; j < 128; j++)
                    dot += int(x[t * k + b * 128 + j]) * (((r[32 * (b % 2) + j % 32] >> (2 * (j / 32))) & 3) - 1);
                uint16_t d;
                memcpy(&d, r + 64 + 2 * (b % 2), 2);
                s += dot * f16_to_f32(d);
            }
            expected[t * m + i] = s;
        }
    for (int threads : {1, 3}) {
        set_threads(threads);
        for (int batch : {1, 2, 3, 4, 5, 6, 7, 12, 13}) {
            parallel_for(m / tile_rows, [&](int tile) { w.rows(a.data(), batch, y.data(), tile, 1); });
            for (int i = 0; i < m * batch; i++)
                if (y[i] != expected[i])
                    return fail("product", i, y[i], expected[i]);
        }
    }
    return true;
}

// The vector code must round, clamp and pick the sign of the peak exactly as the scalar reference.
bool quantizing() {
    const int width = 256 * 6;
    std::vector<float> x(width);
    for (auto& v : x)
        v = uniform(-3, 3);
    std::fill(x.begin(), x.begin() + 256, 0.f);
    x[256 + 9] = -7, x[256 + 200] = 7; // equal magnitudes, the negative one first
    x[512 + 30] = 5, x[512 + 31] = -5; // the positive one first
    x[768 + 255] = -4;                 // a negative peak in the last lane
    for (int j = 1024; j < 1280; j++)  // values that land on .5 after scaling
        x[j] = (j % 2 ? 1 : -1) * (j % 127 + 0.5f);
    x[1024] = 127;
    std::vector<Input> got(width / 128), expected(width / 128);
    memset(got.data(), 0, got.size() * sizeof(Input));
    memset(expected.data(), 0, expected.size() * sizeof(Input));
    kernels().quantize(x.data(), got.data(), width);
    plain_kernels().quantize(x.data(), expected.data(), width);
    for (size_t i = 0; i < got.size(); i++)
        if (memcmp(&got[i], &expected[i], sizeof(Input)))
            return fail("quantize block", i, got[i].scale, expected[i].scale);
    return true;
}

bool halves() {
    std::vector<float> x(256);
    for (auto& v : x)
        v = uniform(-1, 1) * std::pow(10.f, uniform(-9, 6));
    float edge[] = {0, -0.f, 65504, 65520, -65520, 1e9, 6e-8f, 2.98e-8f, 2.99e-8f, 1 + 1 / 2048.f, 1 + 3 / 2048.f};
    std::copy(std::begin(edge), std::end(edge), x.begin());
    std::vector<uint16_t> y(x.size());
    kernels().halve(x.data(), y.data(), x.size());
    for (size_t i = 0; i < x.size(); i++)
        if (y[i] != f32_to_f16(x[i]))
            return fail("half", i, y[i], f32_to_f16(x[i]));
    return true;
}

bool activation() {
    std::vector<float> gate(512), up(512), y;
    for (int i = 0; i < 512; i++)
        gate[i] = i < 16 ? (i - 8) * 30.f : uniform(-12, 12), up[i] = uniform(-4, 4);
    y = gate;
    kernels().swish(y.data(), up.data(), 512);
    for (int i = 0; i < 512; i++) {
        double expected = gate[i] / (1 + std::exp(-double(gate[i]))) * up[i];
        if (!(std::abs(y[i] - expected) <= 2e-6 * std::abs(expected) + 1e-30))
            return fail("swish", i, y[i], expected);
    }
    return true;
}

bool attention() {
    for (auto [na, nb] : {std::pair{0, 1}, {5, 7}, {338, 33}, {16, 16}, {3, 0}}) {
        const int n = na + nb;
        std::vector<uint16_t> keys(n * 128), values(n * 128);
        std::vector<float> q(256), out(256), scratch(2 * n + 64);
        for (auto& x : keys)
            x = f32_to_f16(uniform(-2, 2));
        for (auto& x : values)
            x = f32_to_f16(uniform(-30, 30));
        for (auto& x : q)
            x = uniform(-3, 3);
        kernels().attend(keys.data(), values.data(), na, keys.data() + na * 128, values.data() + na * 128, nb, q.data(),
                         out.data(), scratch.data());
        for (int h = 0; h < 2; h++) {
            std::vector<double> score(n), expected(128);
            double peak = -INFINITY, total = 0;
            for (int j = 0; j < n; j++) {
                for (int i = 0; i < 128; i++)
                    score[j] += double(f16_to_f32(keys[j * 128 + i])) * q[h * 128 + i];
                peak = std::max(peak, score[j] /= std::sqrt(128.0));
            }
            for (int j = 0; j < n; j++)
                total += score[j] = std::exp(score[j] - peak);
            for (int j = 0; j < n; j++)
                for (int i = 0; i < 128; i++)
                    expected[i] += f16_to_f32(values[j * 128 + i]) * score[j] / total;
            for (int i = 0; i < 128; i++)
                if (!(std::abs(out[h * 128 + i] - expected[i]) <= 2e-3))
                    return fail("attention", na * 1000 + h * 128 + i, out[h * 128 + i], expected[i]);
        }
    }
    return true;
}
} // namespace

int main() {
    if (!(quantizing() && products() && halves() && activation() && attention()))
        return 1;
    std::cout << kernels().name << " ok\n";
}
