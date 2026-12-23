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

#if !defined(__AVX512F__)
// Softmax and GELU only need exp on the negative half-line.
inline V exp_ps(V x) {
#if defined(__AVX2__)
    x = _mm256_max_ps(x, _mm256_set1_ps(-87.f));
    V n = nearest(x * 1.44269504088896341f);
    V power =
        _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23));
#else
    x = vmaxq_f32(x, vdupq_n_f32(-87.f));
    V n = nearest(x * 1.44269504088896341f);
    V power = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127)), 23));
#endif
    V r = (x - n * .693359375f) + n * 2.12194440e-4f;
    V p = r * 1.9875691500e-4f + 1.3981999507e-3f;
    p = p * r + 8.3334519073e-3f;
    p = p * r + 4.1665795894e-2f;
    p = p * r + 1.6666665459e-1f;
    p = p * r + 5.0000001201e-1f;
    return power * (p * (r * r) + (r + 1.f));
}

void softmax(float* s, int n, float scale) {
    float peak = *std::max_element(s, s + n);
    V sums = {};
    int i = 0;
    for (; i + lanes <= n; i += lanes) {
        V a = exp_ps((load(s + i) - peak) * scale);
        std::memcpy(s + i, &a, sizeof a);
        sums += a;
    }
    float sum = 0;
    for (int j = 0; j < lanes; j++)
        sum += sums[j];
    for (; i < n; i++) {
        s[i] = std::exp((s[i] - peak) * scale);
        sum += s[i];
    }
    float inv = 1 / sum;
    for (int j = 0; j < n; j++)
        s[j] *= inv;
}
#endif

void gelu(float* x, int n) {
    for (int i = 0; i < n; i += lanes) {
        V a = load(x + i);

#if defined(__AVX512F__)
        V z = _mm512_abs_ps(a);
#elif defined(__AVX2__)
        V z = _mm256_andnot_ps(_mm256_set1_ps(-0.f), a);
#else
        V z = vabsq_f32(a);
#endif
        z *= .7071067811865475f;
        V t = 1.f / (z * .3275911f + 1.f);
        V p = 1.061405429f * t - 1.453152027f;
        p = (p * t + 1.421413741f) * t - .284496736f;
        V tail = (p * t + .254829592f) * t * exp_ps(-z * z);
#if defined(__AVX512F__)
        _mm512_storeu_ps(
            x + i,
            a * .5f * _mm512_mask_blend_ps(_mm512_cmp_ps_mask(a, _mm512_setzero_ps(), _CMP_LT_OQ), 2.f - tail, tail));
#elif defined(__AVX2__)
        _mm256_storeu_ps(x + i, a * .5f * _mm256_blendv_ps(2.f - tail, tail, a));
#else
        vst1q_f32(x + i, a * .5f * vbslq_f32(vcltzq_f32(a), tail, 2.f - tail));
#endif
    }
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
    static const Ops ops{product, snake, softmax, gelu};
    return ops;
}
} // namespace koneko::audio
