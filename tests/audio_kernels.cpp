#include "audio/ops.h"
#include <iostream>
#include <random>

using namespace koneko::audio;

namespace {
void near(float actual, float ref, float tol) {
    if (!(std::abs(actual - ref) <= tol))
        throw std::runtime_error("audio kernel mismatch: " + std::to_string(actual) + " vs " + std::to_string(ref));
}

void product(int rows, int cols, int dilation, const Ops& ops) {
    constexpr int width = 64, stride = 41, taps = 3;
    Floats x((rows + 6) * width), w(taps * width * 32), y(rows * stride, -42);
    std::mt19937 rng(123);
    // Exactly representable in BF16 too, so a wrong tap or a swapped pair cannot hide in a tolerance.
    for (auto p : {&x, &w})
        for (auto& a : *p)
            a = (int(rng() % 127) - 63) * .015625f;
    int start = dilation < 0 ? 6 : 0;
    Floats px, pw;
    if (ops.pack) {
        px.resize(x.size() / 2);
        pw.resize(w.size() / 2);
        ops.pack(px.data(), x.data(), x.size(), false);
        ops.pack(pw.data(), w.data(), w.size(), true);
    }
    int k = ops.pack ? width / 2 : width;
    ops.product({(ops.pack ? px : x).data() + start * k, (ops.pack ? pw : w).data(), y.data(), rows, cols, k, taps, k,
                 dilation * k, k * 32, stride});
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < stride; j++) {
            float ref = 0;
            if (j < cols) {
                for (int t = 0; t < taps; t++)
                    for (int c = 0; c < width; c++)
                        ref += x[(start + i + t * dilation) * width + c] * w[(t * width + c) * 32 + j];
            } else
                ref = -42;
            near(y[i * stride + j], ref, 0);
        }
}
} // namespace

int main() try {
    float window[16];
    for (int i = 0; i < 16; i++)
        window[i] = .5f - .5f * std::cos(6.2831853f * i / 16);
    Matrix signal(128, 1);
    for (int i = 0; i < signal.n; i++)
        signal[i][0] = std::sin(i * 1.2f);
    auto recovered = istft16(stft16(signal, window), window);
    for (int i = 0; i < signal.n; i++)
        near(recovered[i][0], signal[i][0], 1e-6f);
    const auto& ops = audio_kernels();
    for (int rows : {1, 6, 8})
        for (int dilation : {-3, 1, 3}) {
            for (int cols : {1, 12, 18, 32})
                product(rows, cols, dilation, ops);
            if (auto bf = reduced())
                for (int cols : {1, 12, 18, 32})
                    product(rows, cols, dilation, *bf);
        }
    Floats a(64), b(64), x(64);
    for (int i = 0; i < 64; i++) {
        a[i] = .1f + i * .06f;
        b[i] = 1 / a[i];
        x[i] = (i - 32) * .75f;
    }
    auto original = x;
    ops.snake(x.data(), a.data(), b.data(), 64);
    for (int i = 0; i < 64; i++) {
        float sine = std::sin(original[i] * a[i]);
        near(x[i], original[i] + sine * sine * b[i], 1e-5f);
    }
    if (ops.softmax) {
        x = original;
        ops.softmax(x.data(), 47, .2f);
        double sum = 0;
        for (int i = 0; i < 47; i++)
            sum += std::exp(.2 * original[i]);
        for (int i = 0; i < 47; i++)
            near(x[i], std::exp(.2 * original[i]) / sum, 1e-6f);
        near(x[47], original[47], 0);
    }
    if (ops.gelu) {
        x = original;
        ops.gelu(x.data(), 64);
        for (int i = 0; i < 64; i++)
            near(x[i], original[i] * .5 * (1 + std::erf(original[i] / std::sqrt(2.))), 2e-6f);
    }
} catch (const std::exception& e) {

    std::cerr << e.what() << "\n";
    return 1;
}
