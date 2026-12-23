#include "audio.h"

namespace koneko::audio {
namespace {
constexpr float tau = 6.283185307179586f;

} // namespace

Matrix Decoder::source(const Matrix& mel) {
    auto x = mel;
    for (int id = 1103; id <= 1111; id += 2) {
        x = conv(x, id, 1);
        for (float& a : x.data)
            if (a < 0)
                a = std::expm1(a);
    }
    auto pitch = conv(x, 1113);
    for (float& a : pitch.data)
        a = std::abs(a);
    trace("f0", pitch);
    int n = 480 * mel.n;
    auto phase = random(9, false), noise = random(n * 9);
    auto weights = w[1115].vector(9);
    Matrix harmonics(9, n), s(n, 1);
    parallel_for(9, [&](int h) {
        double cycles = 0;
        float initial = h ? (phase[h] - .5f) * tau : 0;
        for (int t = 0; t < pitch.n; t++) {
            float f = pitch[t][0];
            float delta = f * (h + 1) / 24000.f;
            for (int j = 480 * t; j < 480 * (t + 1); j++) {
                cycles += delta;
                float a = float(cycles);
                float sine = std::sin((a - std::floor(a)) * tau + initial);
                float z = noise[h * n + j];
                harmonics[h][j] = weights[h] * (f > 10 ? .1f * sine + .003f * z : z * (.1f / 3));
            }
        }
    });
    for (int i = 0; i < n; i++) {
        float sum = w[1116].vector(1)[0];
        for (int h = 0; h < 9; h++)
            sum += harmonics[h][i];
        s[i][0] = std::tanh(sum);
    }
    auto spec = stft16(s, w[1117].vector(16));
    trace("input463", spec);
    return spec;
}

Matrix Decoder::residual(const Matrix& x, int id) const {
    Matrix result = x;
    for (int d : {1, 3, 5}) {
        Matrix a = result;
        for (int delta : {d, 1}) {
            auto alpha = w[id].vector(a.c), inv = w[id + 1].vector(a.c);
            auto snake = audio_kernels().snake;
            parallel_for((a.n + 63) / 64, [&](int block) {
                for (int i = 64 * block; i < std::min(a.n, 64 * block + 64); i++)
                    snake(a[i], alpha, inv, a.c);
            });
            a = conv(a, id + 2, delta * (w[id + 2].taps / 2), delta);
            id += 4;
        }
        result.add(a);
    }
    return result;
}

Matrix Decoder::vocoder(const Matrix& mel, const Matrix& spec) const {
    auto x = conv(mel, 1118, 3);
    const int up[] = {8, 5, 3}, pad[] = {4, 3, 2}, down[] = {15, 3, 1};
    const char* names[] = {"input490", "input516", "input543"};
    for (int i = 0; i < 3; i++) {
        int id = 1120 + i * 100;
        x.leaky(.1f);
        x = conv(x, id, pad[i], 1, up[i], true);
        if (i == 2) {
            Matrix reflected(x.n + 1, x.c);
            std::copy_n(x[1], x.c, reflected[0]);
            std::copy(x.data.begin(), x.data.end(), reflected[1]);
            x = std::move(reflected);
        }
        auto src = conv(spec, id + 2, down[i] / 2, 1, down[i]);
        x.add(residual(src, id + 4));
        auto sum = residual(x, id + 28);
        sum.add(residual(x, id + 52));
        sum.add(residual(x, id + 76));
        for (auto& a : sum.data)
            a /= 3;
        x = std::move(sum);
        trace(names[i], x);
    }
    x.leaky(.01f);
    x = conv(x, 1420, 3);
    trace("x425", x);
    for (int i = 0; i < x.n; i++) {
        for (int k = 0; k <= 8; k++) {
            float mag = std::min(100.f, std::exp(x[i][k]));
            float phase = std::sin(x[i][k + 9]);
            float re = mag * std::cos(phase), im = mag * std::sin(phase);
            x[i][k] = re;
            x[i][k + 9] = im;
        }
    }
    auto out = istft16(x, w[1117].vector(16));
    auto fade = w[1422].vector(960);
    for (int i = 0; i < out.n; i++) {
        out[i][0] = std::clamp(out[i][0], -.99f, .99f);
        if (i < 960)
            out[i][0] *= fade[i];
    }
    return out;
}
} // namespace koneko::audio
