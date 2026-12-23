#include "kernels.h"
#include <immintrin.h>

namespace koneko {
namespace {
constexpr int lanes = 16;
using I = __m512i;
using P = I;
using F = __m512;

inline I combine(I a, I b) {
    return _mm512_add_epi32(a, b);
}

inline I broadcast(int x) {
    return _mm512_set1_epi32(x);
}

// Only two 512-bit loads start each cycle. Keep the compiler from loading the weights again for each of the four
// shifts, which made the loads the limit of the tile.
inline I load(const uint8_t* a) {
    I v = _mm512_loadu_si512(a);
    __asm__("" : "+v"(v));
    return v;
}

// A plane's two bits stay where they are, which saves a shift for each product: the sums of plane l are 4^l times
// too large until drop(). The largest byte, 128, times 127 still fits the 16-bit halves of the AVX2 product.
inline I plane(I a, int l) {
    return _mm512_and_si512(a, _mm512_set1_epi8(char(3 << (2 * l))));
}

inline I drop(I a, int l) {
    return _mm512_srai_epi32(a, 2 * l);
}

inline I unpack(I a, int l) {
    return _mm512_and_si512(_mm512_srli_epi32(a, 2 * l), _mm512_set1_epi8(3));
}

inline I product(I s, I q, I x) {
    return _mm512_dpbusd_epi32(s, q, x);
}

inline F half_load(const uint16_t* a) {
    return _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)a));
}

inline F accumulate(F s, I a, F d, float scale) {
    return _mm512_add_ps(s, _mm512_mul_ps(_mm512_cvtepi32_ps(a), _mm512_mul_ps(d, _mm512_set1_ps(scale))));
}

inline void store(float* y, F x) {
    _mm512_storeu_ps(y, x);
}

float dot(const uint16_t* a, const float* b, int n) {
    F sum[4] = {};
    for (int j = 0; j < n; j += 64)
        for (int k = 0; k < 4; k++)
            sum[k] = _mm512_fmadd_ps(half_load(a + j + k * 16), _mm512_loadu_ps(b + j + k * 16), sum[k]);
    return _mm512_reduce_add_ps((sum[0] + sum[1]) + (sum[2] + sum[3]));
}

inline F splat(float x) {
    return _mm512_set1_ps(x);
}

inline F floats(const float* p) {
    return _mm512_loadu_ps(p);
}

inline F plus(F a, F b) {
    return _mm512_add_ps(a, b);
}

inline F minus(F a, F b) {
    return _mm512_sub_ps(a, b);
}

inline F times(F a, F b) {
    return _mm512_mul_ps(a, b);
}

inline F over(F a, F b) {
    return _mm512_div_ps(a, b);
}

inline F larger(F a, F b) {
    return _mm512_max_ps(a, b);
}

inline F smaller(F a, F b) {
    return _mm512_min_ps(a, b);
}

inline F muladd(F a, F b, F c) {
    return _mm512_fmadd_ps(a, b, c);
}

inline F rounded(F x) {
    return _mm512_roundscale_ps(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}

inline F scaled(F y, F n) {
    return _mm512_scalef_ps(y, n);
}

inline float total(F x) {
    return _mm512_reduce_add_ps(x);
}

inline I nearest(F x) {
    return _mm512_cvtps_epi32(x);
}

inline void store_bytes(int8_t* p, I x) {
    _mm_storeu_si128((__m128i*)p, _mm512_cvtepi32_epi8(x));
}

inline void half_store(uint16_t* p, F x) {
    _mm256_storeu_si256((__m256i*)p, _mm512_cvtps_ph(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
}

#include "simd.h"
} // namespace

const Kernels& avx512_kernels() {
    static const Kernels k{"avx512", multiply, dot, attend, quantize, swish, halve};
    return k;
}
} // namespace koneko
