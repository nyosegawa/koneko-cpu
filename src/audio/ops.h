#pragma once
#include "parallel.h"
#include <cmath>
#include <vector>

namespace koneko::audio {
using Floats = std::vector<float>;

struct Matrix {
    int n = 0, c = 0;
    Floats data;
    Matrix() = default;

    Matrix(int rows, int channels) : n(rows), c(channels), data(size_t(rows) * channels) {}

    float* operator[](int i) { return data.data() + size_t(i) * c; }

    const float* operator[](int i) const { return data.data() + size_t(i) * c; }

    void add(const Matrix& b);
    void quantize();
    void leaky(float slope);
};

struct Weight {
    int out, in, taps;
    Floats data;
    bool packed = false;
    const float* mapped = nullptr;
    const float* values() const { return mapped ? mapped : data.data(); }
    const float* vector(int count) const;
};

struct Product {
    const float* x;
    const float* w;
    float* y;
    int rows, cols, width, taps, step, dilation, weight_step, stride;
};

struct Ops {
    void (*product)(const Product&);
    void (*snake)(float*, const float*, const float*, int);
    void (*softmax)(float*, int, float) = nullptr;
    void (*gelu)(float*, int) = nullptr;
    void (*quantize)(float*, int) = nullptr;
    void (*pack)(float*, const float*, int, bool) = nullptr;
};

const Ops* reduced();
const Ops& audio_kernels();

Matrix attention(const Matrix& q, const Matrix& k, const Matrix& v, const Matrix* pos = nullptr,
                 const float* u = nullptr, const float* b = nullptr, int heads = 8);

void layer_norm(Matrix& x, const float* scale, const float* offset, float eps);
Matrix conv1d(const Matrix& x, const Weight& m, const float* offset, int pad = 0, int dilation = 1, int stride = 1,
              bool transpose = false);
Matrix stft16(const Matrix& source, const float* window);
Matrix istft16(const Matrix& spectrum, const float* window);
} // namespace koneko::audio
