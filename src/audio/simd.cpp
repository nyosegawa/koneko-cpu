#include "ops.h"
#include <cstring>
#if defined(__aarch64__)
#include <arm_neon.h>
#else
#include <immintrin.h>
#endif

namespace koneko::audio {
namespace {
#if defined(__AVX512F__)
constexpr int lanes = 16, rows = 8;
using V = __m512;

inline V nearest(V x) {
    return _mm512_roundscale_ps(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}

// e^x to within a few ulp: 2^n times e^r for r = x - n ln 2 in two parts, by the polynomial of Cephes's expf.
inline __m512 exp_ps(__m512 x) {
    x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-87.3f)), _mm512_set1_ps(88.7f));
    const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504088896341f)),
                                          _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693359375f), x);
    r = _mm512_fnmadd_ps(n, _mm512_set1_ps(-2.12194440e-4f), r);
    __m512 p = _mm512_fmadd_ps(_mm512_set1_ps(1.9875691500e-4f), r, _mm512_set1_ps(1.3981999507e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894e-2f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201e-1f));
    p = _mm512_fmadd_ps(p, _mm512_mul_ps(r, r), _mm512_add_ps(r, _mm512_set1_ps(1.0f)));
    return _mm512_scalef_ps(p, n);
}

void softmax(float* s, int n, float scale) {
    V max = _mm512_set1_ps(-INFINITY);
    for (int i = 0; i < n; i += 16) {
        auto mask = n - i >= 16 ? 65535 : (1 << (n - i)) - 1;
        max = _mm512_max_ps(max, _mm512_mask_loadu_ps(max, mask, s + i));
    }
    V peak = _mm512_set1_ps(_mm512_reduce_max_ps(max)), sum = {};
    for (int i = 0; i < n; i += 16) {
        auto mask = n - i >= 16 ? 65535 : (1 << (n - i)) - 1;
        V a = exp_ps((_mm512_maskz_loadu_ps(mask, s + i) - peak) * scale);
        _mm512_mask_storeu_ps(s + i, mask, a);
        sum = _mm512_mask_add_ps(sum, mask, sum, a);
    }
    float inv = 1 / _mm512_reduce_add_ps(sum);
    for (int i = 0; i < n; i++)
        s[i] *= inv;
}

void gelu(float* x, int n) {
    for (int i = 0; i < n; i += 16) {
        V a = _mm512_loadu_ps(x + i);
        V z = _mm512_abs_ps(a) * .7071067811865475f;
        V t = _mm512_set1_ps(1.f) / (z * .3275911f + 1.f);
        V p = 1.061405429f * t - 1.453152027f;
        p = (p * t + 1.421413741f) * t - .284496736f;
        V tail = (p * t + .254829592f) * t * exp_ps(-z * z);
        _mm512_storeu_ps(
            x + i,
            a * .5f * _mm512_mask_blend_ps(_mm512_cmp_ps_mask(a, _mm512_setzero_ps(), _CMP_LT_OQ), 2.f - tail, tail));
    }
}

void quantize(float* x, int n) {
    V peak = _mm512_set1_ps(1e-5f);
    for (int i = 0; i < n; i += 16)
        peak = _mm512_max_ps(peak, _mm512_abs_ps(_mm512_loadu_ps(x + i)));
    float scale = 127.f * (1.f / _mm512_reduce_max_ps(peak));
    for (int i = 0; i < n; i += 16)
        _mm512_storeu_ps(x + i, nearest(_mm512_loadu_ps(x + i) * scale) / scale);
}
#elif defined(__AVX2__)
constexpr int lanes = 8, rows = 4;
using V = __m256;

inline V nearest(V x) {
    return _mm256_round_ps(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}
#else
constexpr int lanes = 4, rows = 8;
using V = float32x4_t;

inline V nearest(V x) {
    return vrndnq_f32(x);
}
#endif
inline V load(const float* p) {
    V v;
    std::memcpy(&v, p, sizeof v);
    return v;
}

template <int R> void tile(const Product& p, int r, int col) {
    V a[R] = {}, b[R] = {};
    for (int t = 0; t < p.taps; t++) {
        auto x = p.x + r * p.step + t * p.dilation;
        auto w = p.w + t * p.weight_step + col;
        for (int k = 0; k < p.width; k++) {
            V lo = load(w + k * 32), hi = load(w + k * 32 + lanes);
#pragma GCC unroll 8
            for (int i = 0; i < R; i++) {
                float f = x[i * p.step + k];
                a[i] += lo * f;
                b[i] += hi * f;
            }
        }
    }
    for (int i = 0; i < R; i++) {
        auto dst = p.y + (r + i) * p.stride + col;
        int n = std::min(p.cols - col, lanes * 2);
        std::memcpy(dst, &a[i], std::min(n, lanes) * sizeof(float));
        if (n > lanes)
            std::memcpy(dst + lanes, &b[i], (n - lanes) * sizeof(float));
    }
}

void product(const Product& p) {
    for (int j = 0; j < p.cols; j += 2 * lanes) {
        int i = 0;
        for (; i + rows <= p.rows; i += rows)
            tile<rows>(p, i, j);
        for (; i < p.rows; i++)
            tile<1>(p, i, j);
    }
}

void snake(float* x, const float* alpha, const float* inv, int n) {
    for (int i = 0; i < n; i += lanes) {
        V a = load(x + i), u = a * load(alpha + i) * .31830988618379067f;
        V r = u - nearest(u), q = r * r;
        V v = q * .0772219822f - .598046124f;
        v = v * q + 2.55003142f;
        v = v * q - 5.16770697f;
        v = v * q + 3.1415925f;
        V s = r * v;
        V y = a + s * s * load(inv + i);
        std::memcpy(x + i, &y, sizeof y);
    }
}
} // namespace

const Ops& AUDIO_SET() {
#if defined(__AVX512F__)
    static const Ops ops{product, snake, softmax, gelu, quantize};
#else
    static const Ops ops{product, snake};
#endif
    return ops;
}
} // namespace koneko::audio
