#include "voice.h"
#include "kernels.h"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <unistd.h>

namespace koneko {
namespace {

// The kernel set is part of the header because the sets round differently.
std::string header(const VoicePrompt& prompt) {
    return "KONEKO3 " + std::string(kernels().name) + " " + prompt.key + " " + std::to_string(prompt.ids.size());
}

KvCache compute(Model& model, const VoicePrompt& prompt) {
    KvCache cache;
    const int n = prompt.ids.size();
    cache.resize(n);
    for (int begin = 0; begin < n; begin += Model::most_rows) {
        std::vector<Row> rows;
        for (int i = begin; i < std::min(begin + Model::most_rows, n); i++)
            rows.push_back({&cache, i, prompt.ids[i]});
        model.run({}, rows, begin ? nullptr : prompt.speaker.data());
    }
    return cache;
}

KvCache read(const VoicePrompt& prompt, const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    std::string line;
    if (!std::getline(f, line) || line != header(prompt))
        throw std::runtime_error(path + ": incompatible voice cache; delete it or give another path");
    KvCache cache;
    cache.resize(prompt.ids.size());
    f.read(cache.key_bytes(), cache.bytes());
    f.read(cache.value_bytes(), cache.bytes());
    if (!f || f.peek() != EOF)
        throw std::runtime_error(path + ": bad voice cache length");
    return cache;
}

void write(const KvCache& cache, const VoicePrompt& prompt, const std::string& path) {
    const auto partial = path + "." + std::to_string(getpid());
    std::ofstream f(partial, std::ios::binary);
    f << header(prompt) << "\n";
    f.write(cache.key_bytes(), cache.bytes());
    f.write(cache.value_bytes(), cache.bytes());
    f.close();
    if (!f)
        throw std::runtime_error("cannot write voice cache " + partial);
    std::filesystem::rename(partial, path);
}

} // namespace

KvCache prepare_voice(Model& model, const VoicePrompt& prompt, const std::string& path, bool& hit) {
    const bool file = path != "-";
    hit = file && std::filesystem::exists(path);
    if (hit)
        return read(prompt, path);
    auto cache = compute(model, prompt);
    if (file)
        write(cache, prompt, path);
    return cache;
}

} // namespace koneko
