#pragma once
#include "audio/audio.h"
#include <iostream>
#include <stdexcept>

namespace koneko::audio {
inline Voice read_voice() {
    Voice v;
    int n;
    if (!(std::cin >> n) || n < 1 || n > 500)
        throw std::runtime_error("invalid prompt length");
    v.tokens.resize(n);
    for (auto& id : v.tokens)
        if (!(std::cin >> id))
            throw std::runtime_error("invalid prompt");
    v.features = Matrix(n * 2, 80);
    v.embedding = Matrix(1, 192);
    for (auto x : {&v.features, &v.embedding})
        for (float& a : x->data)
            if (!(std::cin >> a) || !std::isfinite(a))
                throw std::runtime_error("invalid voice features");
    return v;
}

inline void write_wav(std::ostream& out, const Matrix& audio) {
    auto word = [&](unsigned x, int bytes = 4) {
        for (int i = 0; i < bytes; i++)
            out.put(char(x >> (8 * i)));
    };
    out << "RIFF";
    word(36 + audio.n * 2);
    out << "WAVEfmt ";
    word(16);
    word(1, 2);
    word(1, 2);
    word(24000);
    word(48000);
    word(2, 2);
    word(16, 2);
    out << "data";
    word(audio.n * 2);
    for (float a : audio.data) {
        if (!std::isfinite(a))
            throw std::runtime_error("nonfinite sample");
        word(int(a * 32767), 2);
    }
}

inline void write_wav(const std::string& path, const Matrix& audio) {
    std::ofstream out;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(path, std::ios::binary);
    write_wav(out, audio);
    out.close();
}
} // namespace koneko::audio
