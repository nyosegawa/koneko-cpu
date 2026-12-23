#pragma once

#include <cstdint>
#include <cstring>

namespace koneko {

// float32 to IEEE half precision, to nearest, ties to even; past the half's range to infinity.
inline uint16_t f32_to_f16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint16_t sign = (uint16_t)((u >> 16) & 0x8000u);
    const uint32_t a = u & 0x7fffffffu;
    if (a > 0x7f800000u)
        return (uint16_t)(sign | 0x7e00u);
    if (a >= 0x477ff000u)
        return (uint16_t)(sign | 0x7c00u); // 65520 and above
    if (a >= 0x38800000u) {                // a normal half
        const uint32_t r = a - 0x38000000u;
        const uint32_t h = (r + 0x0fffu + ((r >> 13) & 1u)) >> 13;
        return (uint16_t)(sign | h);
    }
    if (a < 0x33000000u)
        return sign; // below half the least subnormal
    const uint32_t exponent = a >> 23, mantissa = (a & 0x7fffffu) | 0x800000u;
    const uint32_t shift = 126 - exponent; // 14 to 24: the subnormal's bits
    const uint32_t h = mantissa >> shift, rest = mantissa & ((1u << shift) - 1), halfway = 1u << (shift - 1);
    return (uint16_t)(sign | (h + (rest > halfway || (rest == halfway && (h & 1u)))));
}

inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000) << 16;
    uint32_t exponent = (h >> 10) & 0x1f, mantissa = h & 0x3ff, bits;
    if (exponent == 0x1f) {
        bits = sign | 0x7f800000 | (mantissa << 13);
    } else if (exponent != 0) {
        bits = sign | ((exponent + 112) << 23) | (mantissa << 13);
    } else if (mantissa == 0) {
        bits = sign;
    } else {
        exponent = 113;
        while (!(mantissa & 0x400)) {
            mantissa <<= 1;
            exponent--;
        }
        bits = sign | (exponent << 23) | ((mantissa & 0x3ff) << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

} // namespace koneko
