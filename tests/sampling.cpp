// Optional test: compile against the upstream headers, outside the runtime build.
#include "sampling.h"
#include "../src/sampling.h"
#include <fstream>
#include <iostream>
using namespace koneko;

int main(int argc, char** argv) try {
    SamplingSettings official;
    official.pause = 0;
    if (argc < 3)
        throw std::runtime_error("expected config.json and one or more .f32 files");
    kitten::json config;
    std::ifstream(argv[1]) >> config;
    kitten::token_map map(config.at("token_map"));
    for (int k = 2; k < argc; k++) {
        std::ifstream f(argv[k], std::ios::binary);
        std::mt19937 a(1), b(1);
        Ids history;
        std::vector<float> row(output_size);
        int n = 0;
        while (f.read((char*)row.data(), row.size() * sizeof(float))) {
            std::vector<float> full(vocab_size, -1e9f);
            std::copy(row.begin(), row.end(), full.begin() + first_output);
            kitten::process(full, history, 0, map, {});
            filter_scores(row, history, official);
            if (!std::equal(row.begin(), row.end(), full.begin() + first_output))
                throw std::runtime_error("candidate scores differ");
            int t = pick(row, a, false) + first_output;
            if (t != kitten::sample(full, b, false) ||
                pick(row, a, true) + first_output != kitten::sample(full, b, true))
                throw std::runtime_error("sampled tokens differ");
            history.push_back(t);
            n++;
        }
        if (!n || !f.eof() || f.gcount())
            throw std::runtime_error("invalid logit dump");
        std::cout << argv[k] << " " << n << " passed\n";
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
}
