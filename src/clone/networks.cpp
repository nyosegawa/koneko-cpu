#include "clone.h"
#include <cstring>
#include <numeric>

namespace koneko::clone {
Networks::Networks(const string& path) {
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file.open(path, std::ios::binary);
    char magic[8];
    file.read(magic, 8);
    if (std::memcmp(magic, "KNREF001", 8))
        throw std::runtime_error("expected converted voice weights");
    uint32_t layout = 2166136261u;
    for (;;) {
        int dims[4];
        file.read(reinterpret_cast<char*>(dims), sizeof dims);
        auto [len, out, in, taps] = dims;
        if (!len)
            break;
        if (len < 1 || len > 256 || out <= 0 || out > 10000000 || in < 0 || in > 5120 || taps < 0 || taps > 251)
            throw std::runtime_error("invalid voice weight dimensions");
        string name(len, ' ');
        file.read(name.data(), len);
        for (size_t i = 0; i < sizeof dims; ++i)
            layout = (layout ^ reinterpret_cast<unsigned char*>(dims)[i]) * 16777619u;
        for (unsigned char c : name)
            layout = (layout ^ c) * 16777619u;
        size_t count = in ? size_t((out + 31) / 32) * 32 * in * taps : out;
        if (count > 10000000 || !count)
            throw std::runtime_error("invalid voice weight size");
        index[name] = {out, in, taps, int(count), file.tellg()};
        file.seekg(count * 4, std::ios::cur);
    }
    if (layout != 1728200277u)
        throw std::runtime_error("incompatible voice model layout");
}

Weight Networks::read(const string& key) {
    auto a = index.at(key);
    Weight w{a.out, a.in, a.taps, Floats(a.count)};
    file.seekg(a.offset);
    file.read(reinterpret_cast<char*>(w.data.data()), a.count * 4);
    return w;
}

Floats Networks::vector(const string& key, int size) {
    auto w = read(key);
    w.vector(size);
    return std::move(w.data);
}

Matrix Networks::conv(const Matrix& x, const string& key, int pad, int dilation, int stride) {
    auto w = read(key + ".weight");
    auto b = index.count(key + ".bias") ? vector(key + ".bias", w.out) : Floats{};
    return conv1d(x, w, b.empty() ? nullptr : b.data(), pad, dilation, stride);
}

static void gelu(Matrix& x) {
    parallel_for(x.n, [&](int i) {
        for (int j = 0; j < x.c; j++) {
            auto& a = x[i][j];
            a *= 0.5f * (1 + std::erf(a * 0.7071067811865475f));
        }
    });
}

static void rotate(Matrix& x) {
    parallel_for(x.n, [&](int i) {
        for (int k = 0; k < 32; k++) {
            float theta = i / std::pow(10000.f, float(k) / 32);
            float c = std::cos(theta), s = std::sin(theta);
            for (int j = k; j < x.c; j += 64) {
                float a = x[i][j], b = x[i][j + 32];
                x[i][j] = a * c - b * s;
                x[i][j + 32] = a * s + b * c;
            }
        }
    });
}

Matrix Networks::tokenize_window(Matrix x) {
    const string base = "tokenizer.encoder.";
    x = conv(x, base + "conv1", 1, 1, 2);
    gelu(x);
    x = conv(x, base + "conv2", 1, 1, 2);
    gelu(x);
    for (int l = 0; l < 6; l++) {
        string p = base + "blocks." + to_string(l) + ".";
        auto norm = [&](Matrix a, string name) {
            layer_norm(a, vector(p + name + ".weight", a.c).data(), vector(p + name + ".bias", a.c).data(), 1e-5f);
            return a;
        };
        Matrix z = norm(x, "attn_ln");
        auto q = conv(z, p + "attn.query"), k = conv(z, p + "attn.key"), v = conv(z, p + "attn.value");
        rotate(q);
        rotate(k);
        auto y = conv(attention(q, k, v, nullptr, nullptr, nullptr, 20), p + "attn.out");
        auto f = vector(p + "attn.fsmn_block.weight", 31 * x.c);
        parallel_for(x.n, [&](int i) {
            for (int j = 0; j < x.c; j++) {
                float sum = 0;
                for (int t = std::max(0, 15 - i); t < std::min(31, v.n + 15 - i); t++)
                    sum += f[j * 31 + t] * v[i + t - 15][j];
                y[i][j] += v[i][j] + sum;
            }
        });
        x.add(y);
        auto hidden = conv(norm(x, "mlp_ln"), p + "mlp.0");
        gelu(hidden);
        x.add(conv(hidden, p + "mlp.2"));
    }
    return conv(x, "tokenizer.quantizer._codebook.project_down");
}

Matrix Networks::tokenize(const Matrix& mel) {
    if (mel.n <= 3000)
        return tokenize_window(mel);
    Matrix out(0, 8);
    for (int start = 0; start < mel.n; start += 2600) {
        Matrix part(std::min(3000, mel.n - start), mel.c);
        std::copy_n(mel[start], part.data.size(), part[0]);
        Matrix x = tokenize_window(std::move(part));
        int lo = start ? 50 : 0, hi = x.n - (start + 2600 < mel.n ? 50 : 0);
        if (hi > lo)
            out.data.insert(out.data.end(), x.data.begin() + 8 * lo, x.data.begin() + 8 * hi);
    }
    out.n = out.data.size() / 8;
    return out;
}

static Matrix stats(const Matrix& x, bool unbiased) {
    Matrix y(1, 2 * x.c);
    parallel_for(x.c, [&](int j) {
        double sum = 0, ss = 0;
        for (int i = 0; i < x.n; i++)
            sum += x[i][j];
        double mean = sum / x.n;
        for (int i = 0; i < x.n; i++) {
            double diff = x[i][j] - mean;
            ss += diff * diff;
        }
        y[0][j] = mean;
        y[0][x.c + j] = std::sqrt(ss / (x.n - unbiased));
    });
    return y;
}

void Networks::instance(Matrix& x, const string& key) {
    Matrix s = stats(x, false);
    auto gain = vector(key + ".weight", x.c), b = vector(key + ".bias", x.c);
    for (int j = 0; j < x.c; j++) {
        float sd = s[0][x.c + j];
        gain[j] /= std::sqrt(sd * sd + 1e-5f);
    }
    for (int i = 0; i < x.n; i++)
        for (int j = 0; j < x.c; j++)
            x[i][j] = (x[i][j] - s[0][j]) * gain[j] + b[j];
}

void Networks::batch(Matrix& x, const string& key, bool relu) {
    auto m = vector(key + ".running_mean", x.c), v = vector(key + ".running_var", x.c);
    bool affine = index.count(key + ".weight");
    auto a = affine ? vector(key + ".weight", x.c) : Floats(x.c, 1);
    auto b = affine ? vector(key + ".bias", x.c) : Floats(x.c);
    for (int j = 0; j < x.c; j++)
        a[j] /= std::sqrt(v[j] + 1e-5f);
    for (int i = 0; i < x.n; i++)
        for (int j = 0; j < x.c; j++) {
            float val = (x[i][j] - m[j]) * a[j] + b[j];
            x[i][j] = relu ? std::max(0.f, val) : val;
        }
}

Matrix Networks::speaker(Matrix x) {
    instance(x, "sincnet.wav_norm1d");
    for (int l = 0; l < 3; l++) {
        Matrix y = conv(x, "sincnet.conv1d." + to_string(l), 0, 1, l ? 1 : 10);
        if (!l)
            for (auto& a : y.data)
                a = std::abs(a);
        x = Matrix(y.n / 3, y.c);
        for (int i = 0; i < x.n; i++)
            for (int j = 0; j < x.c; j++)
                x[i][j] = std::max({y[i * 3][j], y[i * 3 + 1][j], y[i * 3 + 2][j]});
        instance(x, "sincnet.norm1d." + to_string(l));
        x.leaky(.01f);
    }
    const int dilation[] = {1, 2, 3, 1, 1};
    for (int i = 0; i < 5; i++) {
        x = conv(x, "tdnns." + to_string(i * 3), 0, dilation[i]);
        x.leaky(.01f);
        batch(x, "tdnns." + to_string(i * 3 + 2), false);
    }
    x = conv(stats(x, true), "embedding");
    float norm = std::sqrt(std::inner_product(x.data.begin(), x.data.end(), x.data.begin(), 0.));
    if (norm > 0)
        for (auto& a : x.data)
            a /= norm;
    return x;
}

static void round_bf16(Matrix& x) {
    for (float& a : x.data) {
        uint32_t bits;
        std::memcpy(&bits, &a, 4);
        bits = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000u;
        std::memcpy(&a, &bits, 4);
    }
}

Matrix Networks::project(Matrix x) {
    round_bf16(x);
    x = conv(x, "spk_proj.0");
    round_bf16(x);
    layer_norm(x, vector("spk_proj.1.weight", x.c).data(), vector("spk_proj.1.bias", x.c).data(), 1e-5f);
    round_bf16(x);
    return x;
}

// Stack frequency strips along time, with a zero row between strips for the temporal padding.
Matrix Networks::conv2(const Matrix& x, const string& key, int stride) {
    auto w = read(key + ".weight");
    int width = w.in / w.taps, bands = x.c / width, out = bands / stride;
    Matrix strips((x.n + 1) * out, w.in);
    parallel_for(out, [&](int f) {
        for (int i = 0; i < x.n; i++) {
            float* dst = strips[f * (x.n + 1) + i];
            for (int j = 0; j < width; j++)
                for (int k = 0; k < w.taps; k++) {
                    int bin = f * stride + k - w.taps / 2;
                    if (bin >= 0 && bin < bands)
                        dst[j * w.taps + k] = x[i][bin * width + j];
                }
        }
    });
    auto y = conv1d(strips, w, nullptr, w.taps / 2);
    Matrix result(x.n, out * w.out);
    for (int f = 0; f < out; f++)
        for (int i = 0; i < x.n; i++)
            std::copy_n(y[f * (x.n + 1) + i], w.out, result[i] + f * w.out);
    return result;
}

Matrix Networks::head(Matrix x) {
    const string p = "speaker_encoder.head.";
    auto bn = [&](Matrix& y, const string& name, bool relu = true) {
        int c = y.c;
        y.n *= c / 32;
        y.c = 32;
        batch(y, p + name, relu);
        y.n /= c / 32;
        y.c = c;
    };
    x = conv2(x, p + "conv1");
    bn(x, "bn1");
    for (int l = 1; l <= 2; l++)
        for (int i = 0; i < 2; i++) {
            string k = "layer" + to_string(l) + "." + to_string(i) + ".";
            auto y = conv2(x, p + k + "conv1", i ? 1 : 2);
            bn(y, k + "bn1");
            y = conv2(y, p + k + "conv2");
            bn(y, k + "bn2", false);
            if (!i) {
                x = conv2(x, p + k + "shortcut.0", 2);
                bn(x, k + "shortcut.1", false);
            }
            x.add(y);
            x.leaky(0);
        }
    x = conv2(x, p + "conv2", 2);
    bn(x, "bn2");
    Matrix flat(x.n, x.c);
    for (int i = 0; i < x.n; i++)
        for (int j = 0; j < x.c; j++)
            flat[i][j] = x[i][(j % 10) * 32 + j / 10];
    return flat;
}

Matrix Networks::block(Matrix x, const string& key, int dilation) {
    auto y = x;
    batch(y, key + "nonlinear1.batchnorm");
    y = conv(y, key + "linear1");
    batch(y, key + "nonlinear2.batchnorm");
    auto local = conv(y, key + "cam_layer.linear_local", dilation, dilation);
    Matrix context((y.n + 99) / 100, y.c);
    for (int j = 0; j < y.c; j++) {
        double sum = 0;
        for (int i = 0; i < y.n; i++) {
            sum += y[i][j];
            context[i / 100][j] += y[i][j];
        }
        for (int i = 0; i < context.n; i++)
            context[i][j] = sum / y.n + context[i][j] / std::min(100, y.n - 100 * i);
    }
    context = conv(context, key + "cam_layer.linear1");
    context.leaky(0);
    context = conv(context, key + "cam_layer.linear2");
    Matrix result(x.n, x.c + local.c);
    for (int i = 0; i < x.n; i++) {
        std::copy_n(x[i], x.c, result[i]);
        for (int j = 0; j < local.c; j++)
            result[i][x.c + j] = local[i][j] / (1 + std::exp(-context[i / 100][j]));
    }
    return result;
}

Matrix Networks::camp(Matrix bank) {
    string p = "speaker_encoder.xvector.";
    Matrix x = conv(head(std::move(bank)), p + "tdnn.linear", 2, 1, 2);
    batch(x, p + "tdnn.nonlinear.batchnorm");
    int count[] = {12, 24, 16};
    for (int l = 0; l < 3; l++) {
        string number = to_string(l + 1);
        for (int i = 1; i <= count[l]; i++)
            x = block(std::move(x), p + "block" + number + ".tdnnd" + to_string(i) + ".", l ? 2 : 1);
        batch(x, p + "transit" + number + ".nonlinear.batchnorm");
        x = conv(x, p + "transit" + number + ".linear");
    }
    batch(x, p + "out_nonlinear.batchnorm");
    x = conv(stats(x, true), p + "dense.linear");
    batch(x, p + "dense.nonlinear.batchnorm", false);
    return x;
}
} // namespace koneko::clone
