#include "audio.h"
#include "clock.h"
#include "kernels.h"
#include <cstring>

namespace koneko::audio {
static void require(bool ok) {
    if (!ok)
        throw std::runtime_error("invalid audio dimensions or decoder weights");
}

void Decoder::norm(Matrix& x, int id, float eps) const {
    auto scale = w[id].vector(x.c), offset = w[id + 1].vector(x.c);
    layer_norm(x, scale, offset, eps);
}

Matrix Decoder::conv(const Matrix& x, int id, int pad, int dilation, int stride, bool transpose, bool bias) const {
    const auto& m = w[id];
    return conv1d(x, m, bias ? w[id + 1].vector(m.out) : nullptr, pad, dilation, stride, transpose);
}

Matrix Decoder::project(Matrix x, int id) const {
    x.quantize();
    return conv(x, id);
}

Weights::Weights(const std::string& path, int packed_fd) : entries(1448) {
    files.push_back(map_file(path, 319455036));
    const char* cursor = files.front().get();
    require(!std::memcmp(cursor, "KNAUD001", 8));
    cursor += 8;
    uint32_t layout = 2166136261u;
    size_t remaining = 319455036 - 8;
    for (auto& a : entries) {
        int dims[3];
        require(remaining >= sizeof dims);
        std::memcpy(dims, cursor, sizeof dims);
        cursor += sizeof dims;
        for (int d : dims)
            layout = (layout ^ uint32_t(d)) * 16777619u;
        a.out = dims[0];
        a.in = dims[1];
        a.taps = dims[2];
        require(a.out > 0 && a.out <= 4000000 && a.in >= 0 && a.in <= 2048 && a.taps >= 0 && a.taps <= 32);
        size_t count = a.in ? size_t((a.out + 31) / 32) * 32 * a.in * a.taps : a.out;
        require(count > 0 && count <= 4000000);
        require(remaining >= sizeof dims + count * 4);
        remaining -= sizeof dims + count * 4;
        a.mapped = reinterpret_cast<const float*>(cursor);
        cursor += count * 4;
        if (&a >= &entries[1143] && a.in && a.in % 32 == 0 && a.out % 32 == 0 && reduced()) {
            a.data.resize(count / 2);
            reduced()->pack(a.data.data(), a.mapped, count, true);
            a.mapped = nullptr;
            if (packed_fd >= 0) {
                files.push_back(store_packed(packed_fd, a.data.data(), count * 2));
                a.mapped = reinterpret_cast<const float*>(files.back().get());
                Floats{}.swap(a.data);
            }
            a.packed = true;
        }
    }
    // Layer numbers below refer to one frozen graph. Reject mismatched dimensions before executing it.
    require(remaining == 0 && layout == 543481866u);
}

Decoder::Decoder(const std::string& path, const Voice& voice) : Decoder(std::make_shared<Weights>(path), voice) {}

Decoder::Decoder(std::shared_ptr<const Weights> weights, const Voice& voice)
    : weights_(std::move(weights)), w(weights_->entries), features(voice.features) {
    require(voice.embedding.c == 192 && voice.embedding.n == 1 && features.c == 80 &&
            features.n == 2 * int(voice.tokens.size()));
    Matrix emb = voice.embedding;
    float ss = 0;
    for (float a : emb.data)
        ss += a * a;
    for (auto& a : emb.data)
        a /= std::max(1e-12f, std::sqrt(ss));
    speaker = conv(emb, 1);
    require(speaker.c == 80);
    prepare(voice.tokens);
}

void Decoder::trace(std::string name, const Matrix& x) const {
    if (directory.empty())
        return;
    std::ofstream f;
    f.exceptions(std::ios::failbit | std::ios::badbit);
    f.open(directory + "/" + name + ".f32", std::ios::binary);
    f.write((const char*)x.data.data(), 4 * x.data.size());
}

Floats Decoder::random(int size, bool normal) {
    Floats v(size);
    if (fixed.is_open())
        fixed.read((char*)v.data(), size * 4);
    else {
        std::normal_distribution<float> gaussian;
        std::uniform_real_distribution<float> uniform;
        for (float& a : v)
            a = normal ? gaussian(rng) : uniform(rng);
    }
    return v;
}

Matrix Decoder::decode(std::vector<int> ids, int seed, const std::string& dump, const std::string& noise) {
    if (ids.empty())
        return {};
    directory = dump;
    if (fixed.is_open())
        fixed.close();
    if (!noise.empty()) {
        fixed.exceptions(std::ios::failbit | std::ios::badbit);
        fixed.open(noise, std::ios::binary);
    }
    rng.seed(seed);
    ids.insert(ids.end(), 3, 4299);
    require(ids.size() + features.n / 2 <= 2500);
    double start = now();
    auto h = encode(ids);
    double t = now();
    auto mel = flow(h);
    double s = now();
    auto spec = source(mel);
    double v = now();
    auto wav = vocoder(mel, spec);
    encoder_s = t - start;
    flow_s = s - t;
    source_s = v - s;
    vocoder_s = now() - v;
    trace("wav", wav);
    return wav;
}
} // namespace koneko::audio
