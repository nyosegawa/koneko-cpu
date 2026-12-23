#pragma once
#include "mapping.h"
#include "ops.h"
#include <cmath>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace koneko::audio {
struct Voice {
    std::vector<int> tokens;
    Matrix features, embedding;
};

struct Weights {
    Mapping file;
    std::vector<Weight> entries;
    explicit Weights(const std::string& path);
};

struct Decoder {
    Decoder(std::shared_ptr<const Weights> weights, const Voice& voice, int steps = 1);
    explicit Decoder(const std::string& file, const Voice& voice, int steps = 1);
    Matrix decode(std::vector<int> ids, int seed, const std::string& dump = "", const std::string& noise = "");
    double encoder_s = 0, flow_s = 0, source_s = 0, vocoder_s = 0;

  private:
    std::shared_ptr<const Weights> weights_;
    const std::vector<Weight>& w;
    Matrix prefix, boundary, history, features, speaker;
    Matrix prompt_q, prompt_k, prompt_v;
    int steps;
    void prepare(const std::vector<int>& ids);
    std::string directory;
    std::mt19937 rng;
    std::ifstream fixed;
    Floats random(int size, bool normal = true);
    void trace(std::string name, const Matrix& x) const;
    Matrix conv(const Matrix& x, int id, int pad = 0, int dilation = 1, int stride = 1, bool transpose = false,
                bool bias = true) const;
    Matrix estimate(const Matrix& h, const Matrix& z, int time) const;
    void norm(Matrix& x, int id, float eps = 1e-5f) const;
    Matrix encode_tokens(const std::vector<int>& ids) const;
    Matrix encode(const std::vector<int>& ids) const;
    Matrix flow(const Matrix& h);
    Matrix source(const Matrix& mel);
    Matrix residual(const Matrix& x, int id) const;
    Matrix vocoder(const Matrix& mel, const Matrix& spec) const;
};

} // namespace koneko::audio
