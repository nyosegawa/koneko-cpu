#include "kernels.h"
#include <cstdlib>
#include <stdexcept>
#include <string>
#if defined(__aarch64__) && defined(__linux__)
#include <asm/hwcap.h>
#include <sys/auxv.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#endif
namespace koneko {
static const Kernels& select() {
    const char* env = std::getenv("KONEKO_KERNELS");
    std::string request = env ? env : "";
    auto wants = [&](const char* n) { return request.empty() || request == n; };
#if defined(__x86_64__)
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c") && __builtin_cpu_supports("fma")) {
        if (wants("avx512") && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
            __builtin_cpu_supports("avx512vnni"))
            return avx512_kernels();
        if (wants("avx2"))
            return avx2_kernels();
    }
#elif defined(__aarch64__)
    bool dot = false;
#if defined(__APPLE__)
    int n = 0;
    size_t len = sizeof(n);
    dot = sysctlbyname("hw.optional.arm.FEAT_DotProd", &n, &len, nullptr, 0) == 0 && n;
#elif defined(__linux__)
    dot = getauxval(AT_HWCAP) & HWCAP_ASIMDDP;
#endif
    if (wants("dotprod") && dot)
        return dotprod_kernels();
    if (wants("neon"))
        return neon_kernels();
#endif
    if (wants("plain"))
        return plain_kernels();
    throw std::runtime_error("unsupported kernels: " + request);
}

const Kernels& kernels() {
    static const auto& k = select();
    return k;
}
} // namespace koneko
