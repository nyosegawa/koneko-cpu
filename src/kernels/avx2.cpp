#include "kernels.h"
#include <immintrin.h>

namespace koneko {
namespace {
constexpr int lanes = 8;
using I = __m256i;
using P = I;
using F = __m256;

inline I combine(I a, I b) {
    return _mm256_add_epi32(a, b);
}

inline I broadcast(int x) {
    return _mm256_set1_epi32(x);
}

inline I load(const uint8_t* a) {
    I v = _mm256_loadu_si256((const I*)a);
    __asm__("" : "+x"(v));
    return v;
}

inline I plane(I a, int l) {
    return _mm256_and_si256(a, _mm256_set1_epi8(char(3 << (2 * l))));
}

inline I drop(I a, int l) {
    return _mm256_srai_epi32(a, 2 * l);
}

inline I unpack(I a, int l) {
    return _mm256_and_si256(_mm256_srli_epi32(a, 2 * l), _mm256_set1_epi8(3));
}

inline I product(I s, I q, I x) {
    return _mm256_add_epi32(s, _mm256_madd_epi16(_mm256_maddubs_epi16(q, x), _mm256_set1_epi16(1)));
}

inline F half_load(const uint16_t* a) {
    return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)a));
}

inline F accumulate(F s, I a, F d, float scale) {
    return _mm256_add_ps(s, _mm256_mul_ps(_mm256_cvtepi32_ps(a), _mm256_mul_ps(d, _mm256_set1_ps(scale))));
}

inline void store(float* y, F x) {
    _mm256_storeu_ps(y, x);
}

float dot(const uint16_t* a, const float* b, int n) {
    F sum[4] = {};
    for (int j = 0; j < n; j += 32)
        for (int k = 0; k < 4; k++)
            sum[k] = _mm256_fmadd_ps(half_load(a + j + k * 8), _mm256_loadu_ps(b + j + k * 8), sum[k]);
    F v = (sum[0] + sum[1]) + (sum[2] + sum[3]);
    auto h = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    h = _mm_hadd_ps(h, h);
    return _mm_cvtss_f32(_mm_hadd_ps(h, h));
}

inline F splat(float x) {
    return _mm256_set1_ps(x);
}

inline F floats(const float* p) {
    return _mm256_loadu_ps(p);
}

inline F plus(F a, F b) {
    return _mm256_add_ps(a, b);
}

inline F minus(F a, F b) {
    return _mm256_sub_ps(a, b);
}

inline F times(F a, F b) {
    return _mm256_mul_ps(a, b);
}

inline F over(F a, F b) {
    return _mm256_div_ps(a, b);
}

inline F larger(F a, F b) {
    return _mm256_max_ps(a, b);
}

inline F smaller(F a, F b) {
    return _mm256_min_ps(a, b);
}

inline F muladd(F a, F b, F c) {
    return _mm256_fmadd_ps(a, b, c);
}

inline F rounded(F x) {
    return _mm256_round_ps(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}

inline F scaled(F y, F n) {
    auto bits = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(y, _mm256_castsi256_ps(bits));
}

inline float total(F v) {
    auto h = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    h = _mm_hadd_ps(h, h);
    return _mm_cvtss_f32(_mm_hadd_ps(h, h));
}

inline I nearest(F x) {
    return _mm256_cvtps_epi32(x);
}

inline void store_bytes(int8_t* p, I x) {
    auto w = _mm_packs_epi32(_mm256_castsi256_si128(x), _mm256_extracti128_si256(x, 1));
    _mm_storel_epi64((__m128i*)p, _mm_packs_epi16(w, w));
}

inline void half_store(uint16_t* p, F x) {
    _mm_storeu_si128((__m128i*)p, _mm256_cvtps_ph(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
}

#include "simd.h"
} // namespace

const Kernels& avx2_kernels() {
    static const Kernels k{"avx2", multiply, dot, attend, quantize, swish, halve};
    return k;
}
} // namespace koneko
