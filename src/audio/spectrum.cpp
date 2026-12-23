#include "ops.h"
#include <stdexcept>

namespace koneko::audio {
namespace {
struct Fourier {
    float re[16][9], im[16][9];

    Fourier() {
        for (int t = 0; t < 16; t++)
            for (int k = 0; k < 9; k++) {
                double angle = 6.283185307179586 * (t * k % 16) / 16;
                re[t][k] = std::cos(angle);
                im[t][k] = -std::sin(angle);
            }
    }
};

const Fourier basis;

} // namespace

Matrix stft16(const Matrix& source, const float* window) {
    if (source.c != 1 || source.n < 9)
        throw std::runtime_error("invalid STFT input");
    Matrix spec(source.n / 4 + 1, 18);
    parallel_for((spec.n + 63) / 64, [&](int block) {
        for (int i = 64 * block; i < std::min(spec.n, 64 * block + 64); i++) {
            for (int j = 0; j < 16; j++) {
                int t = std::abs(4 * i + j - 8);
                if (t >= source.n)
                    t = 2 * source.n - 2 - t;
                float s = source[t][0] * window[j];
                for (int k = 0; k <= 8; k++) {
                    spec[i][k] += s * basis.re[j][k];
                    spec[i][k + 9] += s * basis.im[j][k];
                }
            }
        }
    });
    return spec;
}

Matrix istft16(const Matrix& x, const float* window) {
    if (x.c != 18 || x.n < 2)
        throw std::runtime_error("invalid spectrum");
    Matrix out((x.n - 1) * 4, 1);
    Floats norm(out.n);
    for (int i = 0; i < x.n; i++) {
        float frame[16] = {};
        for (int k = 0; k <= 8; k++) {
            float factor = k == 0 || k == 8 ? 1.f : 2.f;
            float re = x[i][k] * factor, im = x[i][k + 9] * factor;
            for (int t = 0; t < 16; t++)
                frame[t] += re * basis.re[t][k] + im * basis.im[t][k];
        }
        for (int t = 0; t < 16; t++) {
            int j = 4 * i + t - 8;
            if (j >= 0 && j < out.n) {
                out[j][0] += frame[t] * window[t];
                norm[j] += window[t] * window[t];
            }
        }
    }
    for (int i = 0; i < out.n; i++)
        out[i][0] /= 16 * norm[i];
    return out;
}
} // namespace koneko::audio
