#pragma once
#include "audio/ops.h"
#include <fstream>
#include <map>
#include <string>

namespace koneko::clone {
using namespace audio;
using std::string;
using std::to_string;

class Networks {
    struct Entry {
        int out, in, taps, count;
        std::streampos offset;
    };

    std::ifstream file;
    std::map<string, Entry> index;
    Weight read(const string& key);
    Matrix block(Matrix x, const string& prefix, int dilation);
    Matrix head(Matrix x);
    Matrix conv2(const Matrix& x, const string& key, int stride = 1);
    void batch(Matrix& x, const string& key, bool relu = true);
    void instance(Matrix& x, const string& key);
    Matrix tokenize_window(Matrix x);
    Matrix conv(const Matrix& x, const string& key, int pad = 0, int dilation = 1, int stride = 1);

  public:
    explicit Networks(const string& path);
    Floats vector(const string& key, int size);
    Matrix speaker(Matrix x);
    Matrix project(Matrix unit);
    Matrix camp(Matrix bank);
    Matrix tokenize(const Matrix& mel);
    Matrix spectrum(const Matrix& wave, const string& type);
    Matrix resample(const Matrix& wave, int src, int dst, bool hq);
};
} // namespace koneko::clone
