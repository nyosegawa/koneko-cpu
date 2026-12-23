#include "kernels.h"
#include "ops.h"
#include <cstring>

namespace koneko::audio {
namespace {
void plain(const Product& p) {
    for (int r = 0; r < p.rows; r++) {
        auto dst = p.y + r * p.stride;
        std::fill_n(dst, p.cols, 0.f);
        for (int t = 0; t < p.taps; t++) {
            auto x = p.x + r * p.step + t * p.dilation;
            auto w = p.w + t * p.weight_step;
            for (int i = 0; i < p.width; i++)
                for (int j = 0; j < p.cols; j++)
                    dst[j] += x[i] * w[i * 32 + j];
        }
    }
}

void snake(float* x, const float* alpha, const float* inv, int n) {
    for (int i = 0; i < n; i++) {
        float s = std::sin(x[i] * alpha[i]);
        x[i] += s * s * inv[i];
    }
}
} // namespace

const Ops& wide_audio_kernels();
const Ops& avx2_audio_kernels();
const Ops& arm_audio_kernels();
const Ops& bf16_audio_kernels();

const Ops* reduced() {
#if defined(__x86_64__)
    if (std::strcmp(kernels().name, "avx512") == 0 && __builtin_cpu_supports("avx512bf16") &&
        !std::getenv("KONEKO_AUDIO_F32"))
        return &bf16_audio_kernels();
#endif
    return nullptr;
}

const Ops& audio_kernels() {
#if defined(__x86_64__)
    if (std::strcmp(kernels().name, "avx512") == 0)
        return wide_audio_kernels();
    if (std::strcmp(kernels().name, "avx2") == 0)
        return avx2_audio_kernels();
#elif defined(__aarch64__)
    if (std::strcmp(kernels().name, "plain") != 0)
        return arm_audio_kernels();
#endif
    static const Ops ops{plain, snake};
    return ops;
}
} // namespace koneko::audio
