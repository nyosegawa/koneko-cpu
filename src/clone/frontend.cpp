#include "clone.h"
#include <complex>
#include <numeric>

namespace koneko::clone {
namespace {
constexpr double pi = 3.141592653589793;
using Complex = std::complex<double>;

struct Transform {
    std::vector<Complex> roots;

    explicit Transform(int n) : roots(n) {
        for (int i = 0; i < n; i++)
            roots[i] = std::polar(1., -2 * pi * i / n);
    }

    // Mixed radices for the 400, 512 and 1920 point transforms.
    void fft(Complex* out, const float* in, int n, int step = 1) const {
        if (n == 1) {
            *out = *in;
            return;
        }
        int radix = n % 2 == 0 ? 2 : n % 3 == 0 ? 3 : 5;
        int size = n / radix;
        for (int i = 0; i < radix; i++)
            fft(out + i * size, in + i * step, size, step * radix);
        for (int i = 0; i < size; i++) {
            Complex tmp[5];
            for (int j = 0; j < radix; j++)
                tmp[j] = out[i + j * size];
            for (int j = 0; j < radix; j++) {
                int k = i + j * size;
                Complex a = tmp[0];
                for (int l = 1; l < radix; l++)
                    a += tmp[l] * roots[(l * k % n) * step];
                out[k] = a;
            }
        }
    }
};

double tap(double t, double width) {
    if (std::abs(t) >= width)
        return 0;
    if (!t)
        return 1;
    double w = std::cos(pi * t / (2 * width));
    return w * w * std::sin(pi * t) / (pi * t);
}
} // namespace

Matrix Networks::resample(const Matrix& wave, int src, int dst, bool hq) {
    if (src == dst)
        return wave;
    int up = dst / std::gcd(src, dst);
    string key = "hq." + to_string(src) + "." + to_string(dst);
    Floats kernel;
    double scale = std::min(1., double(dst) / src) * (hq ? .9568125 : .99);
    int width = hq ? 96 : 6;
    int radius = std::ceil(width / scale);
    if (hq && index.count(key)) {
        kernel = read(key).data;
        radius = kernel.size() / up / 2;
    }
    int64_t num = int64_t(wave.n) * dst;
    // librosa rounds the product up, including when the floating-point ratio leaves one extra sample.
    Matrix out(hq ? int(std::ceil(wave.n * (double(dst) / src))) : int((num + src - 1) / src), 1);
    int valid = hq ? (num + src / 2) / src : out.n;
    parallel_for(std::min(up, valid), [&](int phase) {
        Floats weights;
        if (kernel.empty()) {
            double frac = double((int64_t(phase) * src) % dst) / dst;
            if (!hq)
                frac += (double(float(phase) / up) - double(phase) / up) * (src / std::gcd(src, dst));
            for (int k = -radius; k <= radius; k++)
                weights.push_back(scale * tap((k - frac) * scale, width));
        }
        auto w = kernel.empty() ? weights.data() : kernel.data() + phase * (2 * radius + 1);
        for (int j = phase; j < valid; j += up) {
            int center = int64_t(j) * src / dst;
            double sum = 0;
            for (int k = std::max(-radius, -center); k <= std::min(radius, wave.n - 1 - center); k++)
                sum += wave.data[center + k] * w[k + radius];
            out.data[j] = sum;
        }
    });
    if (!kernel.empty()) {
        auto edge = vector(key + ".edge", 256 * 128);
        for (int j = 0; j < 256; j++)
            out.data[j] += std::inner_product(wave[0], wave[0] + 128, edge.data() + 128 * j, 0.);
    }
    return out;
}

Matrix Networks::spectrum(const Matrix& wave, const string& type) {
    bool bank = type == "bank", mel = type == "mel";
    int n = mel ? 1920 : bank ? 512 : 400, win = mel ? 1920 : 400, bands = type == "log" ? 128 : 80;
    int hop = mel ? 480 : 160, pad = mel ? 720 : bank ? 0 : 200;
    Matrix y(bank ? 1 + (wave.n - win) / hop : wave.n / hop, bands);
    Transform transform(n);
    auto window = vector(type + ".window", win), filters = vector(type, bands * (n / 2 + 1));
    parallel_for(y.n, [&](int i) {
        Floats frame(n);
        for (int k = 0; k < win; k++) {
            int at = std::abs(i * hop + k - pad);
            if (at >= wave.n)
                at = 2 * wave.n - 2 - at;
            frame[k] = wave.data[at];
        }
        if (bank) {
            float dc = std::accumulate(frame.begin(), frame.end(), 0.) / win;
            for (int k = win - 1; k >= 0; k--)
                frame[k] = (frame[k] - dc) - .97f * (frame[std::max(0, k - 1)] - dc);
        }
        for (int k = 0; k < win; k++)
            frame[k] *= window[k];
        std::vector<Complex> spectrum(n);
        transform.fft(spectrum.data(), frame.data(), n);
        for (int k = 0; k <= n / 2; k++) {
            float p = std::norm(spectrum[k]);
            frame[k] = mel ? std::sqrt(p + 1e-9f) : p;
        }
        for (int j = 0; j < bands; j++) {
            auto f = filters.data() + j * (n / 2 + 1);
            float a = std::inner_product(f, f + n / 2 + 1, frame.begin(), 0.f);
            y[i][j] = bank  ? std::log(std::max(a, 1.1920929e-7f))
                      : mel ? std::log(std::max(a, 1e-5f))
                            : std::log10(std::max(a, 1e-10f));
        }
    });
    if (bank) {
        for (int j = 0; j < bands; j++) {
            double sum = 0;
            for (int i = 0; i < y.n; i++)
                sum += y[i][j];
            for (int i = 0; i < y.n; i++)
                y[i][j] -= float(sum / y.n);
        }
    } else if (!mel) {
        float low = *std::max_element(y.data.begin(), y.data.end()) - 8;
        for (auto& a : y.data)
            a = (std::max(low, a) + 4) / 4;
    }
    return y;
}
} // namespace koneko::clone
