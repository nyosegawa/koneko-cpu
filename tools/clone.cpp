#include "clone/clone.h"
#include "cores.h"
#include <iomanip>
#include <iostream>

using namespace koneko;
using namespace koneko::clone;

namespace {
struct Trace {
    string dest, reference;

    Matrix stage(const string& name, Matrix x, bool replace = true) const {
        if (!dest.empty()) {
            std::ofstream out;
            out.exceptions(std::ios::badbit | std::ios::failbit);
            out.open(dest + "/" + name + ".f32", std::ios::binary);
            out.write(reinterpret_cast<const char*>(x[0]), x.data.size() * 4);
        }
        if (replace && !reference.empty()) {
            std::ifstream in;
            in.exceptions(std::ios::badbit | std::ios::failbit);
            in.open(reference + "/" + name + ".f32", std::ios::binary);
            in.read(reinterpret_cast<char*>(x[0]), x.data.size() * 4);
            if (in.peek() != EOF)
                throw std::runtime_error("reference length mismatch: " + name);
        }
        return x;
    }
};

void values(const Matrix& x) {
    for (float a : x.data) {
        if (!std::isfinite(a))
            throw std::runtime_error("non-finite voice feature");
        std::cout << a << ' ';
    }
    std::cout << '\n';
}

void tokens(const Matrix& x) {
    for (int i = 0; i < x.n; i++) {
        int code = 0;
        for (int j = 7; j >= 0; j--) {
            float v = x[i][j];
            if (!std::isfinite(v))
                throw std::runtime_error("non-finite speech projection");
            code = code * 3 + 1 + int(std::nearbyint(.9990000128746033f * std::tanh(v)));
        }
        std::cout << code << ' ';
    }
    std::cout << '\n';
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 8)
        throw std::runtime_error("use tools/clone.py");
    Networks net(argv[1]);
    int rate = std::stoi(argv[2]), count = std::stoi(argv[3]), threads = std::stoi(argv[4]);
    if (rate < 8000 || rate > 384000 || count < rate || count > rate * 120)
        throw std::runtime_error("expected 1 to 120 seconds of audio at 8 to 384 kHz");
    set_threads(threads ? threads : default_threads());
    Trace trace{argv[5], argv[6]};
    Matrix input(count, 1);
    if (!std::cin.read(reinterpret_cast<char*>(input[0]), count * 4))
        throw std::runtime_error("short waveform");
    std::cout << std::setprecision(9);
    auto wave = trace.stage("wave", net.resample(input, rate, 16000, false));
    auto unit = trace.stage("unit", net.speaker(std::move(wave)));
    values(trace.stage("speaker", net.project(unit), false));
    auto full = trace.stage("full", net.resample(input, rate, 16000, true));
    auto clip = net.resample(input, rate, 24000, true);
    int seconds = std::stoi(argv[7]);
    if (seconds < 1 || seconds > 10)
        throw std::runtime_error("expected 1 to 10 seconds for the decoder");
    Matrix tiled(seconds * 24000, 1);
    for (int i = 0; i < tiled.n; i++)
        tiled.data[i] = clip.data[i % clip.n];
    clip = trace.stage("clip", std::move(tiled));
    auto prompt = trace.stage("prompt", net.resample(clip, 24000, 16000, false));
    auto tokenize = [&](const string& name, const Matrix& signal) {
        auto mel = trace.stage(name + "_mel", net.spectrum(signal, "log"));
        return trace.stage(name + "_proj", net.tokenize(mel), false);
    };
    tokens(tokenize("full", full));
    auto codes = tokenize("prompt", prompt);
    auto features = trace.stage("prompt_feat", net.spectrum(clip, "mel"), false);
    codes.n = std::min(codes.n, features.n / 2);
    tokens(codes);
    features.data.resize(2 * codes.n * 80);
    values(features);
    auto bank = trace.stage("bank", net.spectrum(prompt, "bank"));
    values(trace.stage("embedding", net.camp(std::move(bank)), false));
} catch (const std::exception& e) {

    std::cerr << "voice preparation failed: " << e.what() << "\n";
    return 1;
}
