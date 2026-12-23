#include "ops.h"
#include <stdexcept>

namespace koneko::audio {
const float* Weight::vector(int count) const {
    if (in || out != count)
        throw std::runtime_error("invalid audio vector");
    return values();
}

void Matrix::add(const Matrix& b) {
    if (n != b.n || c != b.c)
        throw std::runtime_error("incompatible matrices");
    parallel_for((n + 63) / 64, [&](int part) {
        for (int i = part * 64 * c; i < std::min(n, (part + 1) * 64) * c; i++)
            data[i] += b.data[i];
    });
}

void Matrix::quantize() {
    parallel_for(n, [&](int r) {
        auto p = (*this)[r];
        if (auto op = audio_kernels().quantize; op && c % 16 == 0)
            return op(p, c);
        float peak = 1e-5f;
        for (int i = 0; i < c; i++)
            peak = std::max(peak, std::abs(p[i]));
        float scale = 127.f * (1.f / peak);
        for (int i = 0; i < c; i++)
            p[i] = std::nearbyint(p[i] * scale) / scale;
    });
}

void Matrix::leaky(float slope) {
    for (float& a : data)
        if (a < 0)
            a *= slope;
}

void layer_norm(Matrix& x, const float* scale, const float* offset, float eps) {
    parallel_for(x.n, [&](int j) {
        auto a = x[j];
        double sum = 0, ss = 0;
        for (int i = 0; i < x.c; i++)
            sum += a[i];
        float mean = sum / x.c;
        for (int i = 0; i < x.c; i++)
            ss += (a[i] - mean) * (a[i] - mean);
        float inv = 1 / std::sqrt(float(ss / x.c) + eps);
        for (int i = 0; i < x.c; i++)
            a[i] = (a[i] - mean) * inv * scale[i] + offset[i];
    });
}

Matrix conv1d(const Matrix& x, const Weight& m, const float* offset, int pad, int dilation, int stride,
              bool transpose) {
    if (m.in != x.c || m.taps <= 0 || stride <= 0 || dilation <= 0 || pad < 0 || !x.n || (transpose && dilation != 1))
        throw std::runtime_error("invalid convolution");
    int len =
        transpose ? (x.n - 1) * stride + m.taps - 2 * pad : (x.n + 2 * pad - dilation * (m.taps - 1) - 1) / stride + 1;
    if (len <= 0)
        throw std::runtime_error("empty convolution");
    Matrix y(len, m.out);

    auto product = m.packed ? reduced()->product : audio_kernels().product;
    int width = x.c;
    Floats packed;
    const float* input = x[0];
    if (m.packed) {
        width /= 2;
        packed.resize(x.data.size() / 2);
        reduced()->pack(packed.data(), input, x.data.size(), false);
        input = packed.data();
    }
    int phases = transpose ? stride : 1;
    int panels = (m.out + 31) / 32;
    // In a transposed convolution, output rows of the same phase see the same taps, in reverse order.
    parallel_for(phases * ((len / phases + 64) / 64), [&](int block) {
        int phase = block % phases, first = block / phases * 64;
        int end = std::min(first + 64, (len - 1 - phase) / phases + 1);
        int tap = transpose ? (phase + pad) % stride : 0;
        int taps = transpose ? (m.taps - 1 - tap) / stride + 1 : m.taps;
        int step = transpose ? 1 : stride;
        int delta = transpose ? -1 : dilation;
        for (int r = first; r < end;) {
            int start = transpose ? r + (phase + pad) / stride : r * stride - pad;
            int lo = std::max(0, delta > 0 ? (-start + delta - 1) / delta : start - x.n + 1);
            int hi = std::min(taps, delta > 0 ? (x.n - 1 - start) / delta + 1 : start + 1);
            int rows = 1;
            if (lo == 0 && hi == taps)
                rows = std::min({8, end - r, (x.n - 1 - start - std::max(0, delta * (taps - 1))) / step + 1});
            int out = phase + r * phases;
            if (hi > lo)
                for (int j = 0; j < panels; j++) {
                    int col = j * 32;
                    product({input + (start + lo * delta) * width,
                             m.values() + size_t(j * m.taps + tap + lo * phases) * width * 32, y[out] + col, rows,
                             std::min(32, y.c - col), width, hi - lo, step * width, delta * width, phases * width * 32,
                             phases * y.c});
                }
            if (offset)
                for (int i = 0; i < rows; i++) {
                    auto dst = y[out + i * phases];
                    for (int j = 0; j < y.c; j++)
                        dst[j] += offset[j];
                }
            r += rows;
        }
    });
    return y;
}

} // namespace koneko::audio
