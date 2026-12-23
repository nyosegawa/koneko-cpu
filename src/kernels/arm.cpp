#include "kernels.h"
#include <arm_neon.h>

namespace koneko {
namespace {
constexpr int lanes = 4;
using F = float32x4_t;
using I = int32x4_t;

inline I combine(I a, I b) {
    return vaddq_s32(a, b);
}

inline I broadcast(int x) {
    return vdupq_n_s32(x);
}

using P = uint8x16_t;

inline P load(const uint8_t* a) {
    return vld1q_u8(a);
}

inline auto plane(uint8x16_t a, int l) {
    return vreinterpretq_s8_u8(vandq_u8(vshlq_u8(a, vdupq_n_s8(-2 * l)), vdupq_n_u8(3)));
}

inline I drop(I a, int) {
    return a;
}

inline auto unpack(uint8x16_t a, int l) {
    return plane(a, l);
}

inline I product(I s, int8x16_t q, I x) {
    auto a = vreinterpretq_s8_s32(x);
#ifdef DOTPROD
    return vdotq_s32(s, q, a);
#else
    auto lo = vmull_s8(vget_low_s8(q), vget_low_s8(a));
    auto hi = vmull_high_s8(q, a);
    return vaddq_s32(s, vpaddq_s32(vpaddlq_s16(lo), vpaddlq_s16(hi)));
#endif
}

inline F half_load(const uint16_t* a) {
    return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(a)));
}

inline F accumulate(F s, I a, F d, float scale) {
    return vaddq_f32(s, vmulq_f32(vcvtq_f32_s32(a), vmulq_n_f32(d, scale)));
}

inline void store(float* y, F x) {
    vst1q_f32(y, x);
}

float dot(const uint16_t* a, const float* b, int n) {
    F sum[4] = {};
    for (int j = 0; j < n; j += 16)
        for (int k = 0; k < 4; k++)
            sum[k] = vfmaq_f32(sum[k], half_load(a + j + k * 4), vld1q_f32(b + j + k * 4));
    return vaddvq_f32((sum[0] + sum[1]) + (sum[2] + sum[3]));
}

inline F splat(float x) {
    return vdupq_n_f32(x);
}

inline F floats(const float* p) {
    return vld1q_f32(p);
}

inline F plus(F a, F b) {
    return vaddq_f32(a, b);
}

inline F minus(F a, F b) {
    return vsubq_f32(a, b);
}

inline F times(F a, F b) {
    return vmulq_f32(a, b);
}

inline F over(F a, F b) {
    return vdivq_f32(a, b);
}

inline F larger(F a, F b) {
    return vmaxq_f32(a, b);
}

inline F smaller(F a, F b) {
    return vminq_f32(a, b);
}

inline F muladd(F a, F b, F c) {
    return vfmaq_f32(c, a, b);
}

inline F rounded(F x) {
    return vrndnq_f32(x);
}

inline F scaled(F y, F n) {
    auto bits = vshlq_n_s32(vaddq_s32(vcvtnq_s32_f32(n), vdupq_n_s32(127)), 23);
    return vmulq_f32(y, vreinterpretq_f32_s32(bits));
}

inline float total(F x) {
    return vaddvq_f32(x);
}

inline I nearest(F x) {
    return vcvtnq_s32_f32(x);
}

inline void store_bytes(int8_t* p, I x) {
    auto w = vqmovn_s32(x);
    vst1_lane_s32((int32_t*)p, vreinterpret_s32_s8(vqmovn_s16(vcombine_s16(w, w))), 0);
}

inline void half_store(uint16_t* p, F x) {
    vst1_u16(p, vreinterpret_u16_f16(vcvt_f16_f32(x)));
}

#include "simd.h"
} // namespace
#ifdef DOTPROD
const Kernels& dotprod_kernels() {
    static const Kernels k{"dotprod", multiply, dot, attend, quantize, swish, halve};
    return k;
}
#else
const Kernels& neon_kernels() {
    static const Kernels k{"neon", multiply, dot, attend, quantize, swish, halve};
    return k;
}
#endif
} // namespace koneko
