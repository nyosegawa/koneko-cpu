#include "ops.h"
#include <cstring>
#include <immintrin.h>

namespace koneko::audio {
namespace {
void pack(float* dst, const float* src, int n, bool weights) {
    if (weights) {
        for (int i = 0; i < n; i += 64) {
            for (int j = 0; j < 32; j += 16) {
                auto a = _mm512_loadu_ps(src + i + j), b = _mm512_loadu_ps(src + i + j + 32);
                auto lo = _mm512_cvtepu16_epi32((__m256i)_mm512_cvtneps_pbh(a));
                auto hi = _mm512_cvtepu16_epi32((__m256i)_mm512_cvtneps_pbh(b));
                _mm512_storeu_si512(dst + i / 2 + j, _mm512_or_si512(lo, _mm512_slli_epi32(hi, 16)));
            }
        }
    } else {
        for (int i = 0; i < n; i += 32) {
            auto v = _mm512_cvtne2ps_pbh(_mm512_loadu_ps(src + i + 16), _mm512_loadu_ps(src + i));
            _mm512_storeu_si512(dst + i / 2, (__m512i)v);
        }
    }
}

template <int R> void tile(const Product& p, int row) {
    __m512 a[R] = {}, b[R] = {};
    for (int t = 0; t < p.taps; t++) {
        auto x = p.x + row * p.step + t * p.dilation;
        auto w = p.w + t * p.weight_step;
        for (int k = 0; k < p.width; k++) {
            auto lo = (__m512bh)_mm512_loadu_si512(w + k * 32);
            auto hi = (__m512bh)_mm512_loadu_si512(w + k * 32 + 16);
#pragma GCC unroll 8
            for (int i = 0; i < R; i++) {
                auto v = (__m512bh)_mm512_set1_ps(x[i * p.step + k]);
                a[i] = _mm512_dpbf16_ps(a[i], lo, v);
                b[i] = _mm512_dpbf16_ps(b[i], hi, v);
            }
        }
    }
    for (int i = 0; i < R; i++) {
        auto dst = p.y + (row + i) * p.stride;
        if (p.cols == 32) {
            _mm512_storeu_ps(dst, a[i]);
            _mm512_storeu_ps(dst + 16, b[i]);
        } else {
            unsigned mask = (1u << p.cols) - 1;
            _mm512_mask_storeu_ps(dst, mask, a[i]);
            if (p.cols > 16)
                _mm512_mask_storeu_ps(dst + 16, mask >> 16, b[i]);
        }
    }
}

void product(const Product& p) {
    if (p.rows == 8)
        tile<8>(p, 0);
    else
        for (int i = 0; i < p.rows; i++)
            tile<1>(p, i);
}
} // namespace

const Ops& bf16_audio_kernels() {
    static const Ops ops{product, nullptr, nullptr, nullptr, pack};
    return ops;
}
} // namespace koneko::audio
