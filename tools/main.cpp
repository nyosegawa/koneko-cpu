// The engine behind tools/generate.py: reads one request as numbers on stdin and writes a JSON report.
#include "audio.h"
#include "clock.h"
#include "cores.h"
#include "generate.h"
#include "kernels.h"
#include "parallel.h"
#include "voice.h"
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace koneko;

namespace {

struct Request {
    int threads;
    Settings settings;
    VoicePrompt voice;
    std::vector<Sentence> sentences;
};

int read_number(int low, int high) {
    int x;
    if (!(std::cin >> x) || x < low || x > high)
        throw std::runtime_error("invalid request");
    return x;
}

Ids read_ids() {
    Ids ids(read_number(0, 4096));
    for (int& id : ids)
        id = read_number(0, vocab_size - 1);
    return ids;
}

VoicePrompt read_prompt(std::string key) {
    VoicePrompt v;
    v.key = std::move(key);
    v.speaker.resize(Model::width);
    for (float& x : v.speaker)
        if (!(std::cin >> x) || !std::isfinite(x))
            throw std::runtime_error("invalid speaker");
    v.ids = read_ids();
    if (v.ids.empty())
        throw std::runtime_error("missing speaker position");
    return v;
}

Request read_request() {
    Request r;
    r.threads = read_number(0, 256);
    r.settings.seed = read_number(0, 2147483647);
    r.settings.max_tokens = read_number(1, 4096);
    r.settings.greedy = read_number(0, 1);
    r.settings.forced = read_number(0, 1);
    r.settings.tune = r.threads == 0;
    const char* guess = std::getenv("KONEKO_GUESS");
    r.settings.guess = !(guess && std::string(guess) == "0");
    std::cin >> r.voice.key;
    r.voice = read_prompt(std::move(r.voice.key));
    r.sentences.resize(read_number(1, 32));
    for (auto& s : r.sentences) {
        s.limit = read_number(0, 4096);
        s.prompt = read_ids();
        s.forced = read_ids();
    }
    return r;
}

// Step by step across the sentences, whatever pass produced each row.
void write_logits(const std::vector<Speech>& speeches, std::ofstream& f) {
    size_t steps = 0;
    for (auto& s : speeches)
        steps = std::max(steps, s.logits.size());
    for (size_t t = 0; t < steps; t++)
        for (auto& s : speeches)
            if (t < s.logits.size())
                f.write((const char*)s.logits[t].data(), s.logits[t].size() * sizeof(float));
    f.close();
}

// Writes the fields of one JSON object.
class Json {
  public:
    Json() { std::cout << "{"; }

    void close() { std::cout << "}"; }

    void field(const char* name, const std::string& text) { key(name) << '"' << text << '"'; }

    void field(const char* name, int number) { key(name) << number; }

    void field(const char* name, double number) { key(name) << number; }

    void field(const char* name, bool value) { key(name) << (value ? "true" : "false"); }

    void field(const char* name, const Ids& ids) {
        key(name) << "[";
        for (size_t i = 0; i < ids.size(); i++)
            std::cout << (i ? "," : "") << ids[i];
        std::cout << "]";
    }

    std::ostream& key(const char* name) {
        std::cout << (first_ ? "" : ",") << '"' << name << "\":";
        first_ = false;
        return std::cout;
    }

  private:
    bool first_ = true;
};

void write_chunks(const std::vector<Speech>& speeches) {
    std::cout << "[";
    for (size_t i = 0; i < speeches.size(); i++) {
        std::cout << (i ? "," : "");
        Json chunk;
        chunk.field("generated", speeches[i].generated);
        chunk.field("audio_tokens", speeches[i].codes);
        chunk.field("terminated", speeches[i].ended);
        const auto& s = speeches[i];
        chunk.field("seed", s.seed);
        chunk.field("retries", int(s.discarded.size()));
        chunk.key("discarded") << "[";
        for (size_t j = 0; j < s.discarded.size(); ++j) {
            if (j)
                std::cout << ",";
            Json attempt;
            attempt.field("tokens", s.discarded[j]);
            attempt.field("reason", s.reasons[j]);
            attempt.close();
        }
        std::cout << "]";
        if (!s.failure.empty())
            chunk.field("failure", s.failure);
        chunk.close();
    }
    std::cout << "]";
}

// The two workers have independent thread pools. Only the frontend accepts external requests.
void language(const std::string& path, int fd) {
    Gguf file(path);
    Model model(file, fd);
    file.release_pages();
    std::vector<KvCache> voices;
    int count = read_number(1, 32);
    for (int i = 0; i < count; i++) {
        bool hit;
        voices.push_back(prepare_voice(model, read_prompt("-"), "-", hit));
    }
    std::cout << "ready" << std::endl;
    int index;
    while (std::cin >> index) {
        if (index == -1) {
            model.release_pages();
            file.release_pages();
            continue;
        }
        Settings settings;
        settings.seed = read_number(0, 2147483647);
        std::vector<Sentence> sentences(read_number(1, 32));
        for (auto& s : sentences) {
            s.limit = read_number(1, 4096);
            s.prompt = read_ids();
        }
        Stats stats;
        write_chunks(generate(model, voices.at(index), sentences, settings, stats));
        std::cout << std::endl;
    }
}

void render(const std::string& path, int) {
    auto weights = std::make_shared<audio::Weights>(path);
    int steps = read_number(1, 2);
    std::vector<std::unique_ptr<audio::Decoder>> voices;
    int count = read_number(1, 32);
    for (int i = 0; i < count; i++)
        voices.push_back(std::make_unique<audio::Decoder>(weights, audio::read_voice(), steps));
    std::cout << "ready" << std::endl;
    int index;
    while (std::cin >> index) {
        if (index == -1) {
            weights->file.release_pages();
            continue;
        }
        int seed = read_number(0, 2147483647);
        auto codes = read_ids();
        auto wav = voices.at(index)->decode(codes, seed);
        std::cout << 44 + 2 * wav.n << "\n";
        audio::write_wav(std::cout, wav);
        std::cout.flush();
    }
}

void run(const std::string& model_path, const std::string& cache_path, const std::string& logits_path, int argc,
         char** argv) {
    const double start = now();
    auto request = read_request();
    const int configured = request.threads ? request.threads : default_threads();
    set_threads(configured);
    std::ofstream logits;
    if (logits_path != "-") {
        request.settings.keep_logits = true;
        logits.exceptions(std::ios::failbit | std::ios::badbit);
        logits.open(logits_path, std::ios::binary);
    }
    if (argc != 4 && argc != 5 + int(request.sentences.size()))
        throw std::runtime_error("expected a WAV per sentence");
    Json report;
    std::vector<Speech> speeches;
    {
        const Gguf file(model_path);
        Model model(file);
        const double loaded = now();
        bool hit;
        const auto voice = prepare_voice(model, request.voice, cache_path, hit);
        const double ready = now();
        Stats stats;
        speeches = generate(model, voice, request.sentences, request.settings, stats);
        if (logits.is_open())
            write_logits(speeches, logits);

        report.field("kernels", std::string(kernels().name));
        report.field("threads", configured);
        report.field("decode_threads", threads());
        report.field("load_s", loaded - start);
        report.field("cache_hit", hit);
        report.field("voice_s", ready - loaded);
        report.field("prefill_s", stats.prefill);
        report.field("decode_s", stats.decode);
        report.field("passes", stats.passes);
        report.field("guessed", stats.guessed);
        report.field("accepted", stats.accepted);
        report.field("matrix_s", model.timing.matrix);
        report.field("attention_s", model.timing.attention);
        report.field("other_s", model.timing.other);
        report.field("logits_s", model.timing.logits);
        report.field("sample_s", stats.sampling);
    }
    // Release the language model before loading the decoder on small VMs.
    if (argc > 4) {
        double load = now();
        int steps = read_number(1, 2);
        audio::Decoder decoder(argv[4], audio::read_voice(), steps);
        double start = now();
        report.field("decoder_load_s", start - load);
        double encoder = 0, flow = 0, source = 0, vocoder = 0;
        for (size_t i = 0; i < speeches.size(); i++) {
            auto wav = decoder.decode(speeches[i].codes, speeches[i].seed);
            audio::write_wav(argv[5 + i], wav);
            if (wav.n) {
                encoder += decoder.encoder_s;
                flow += decoder.flow_s;
                source += decoder.source_s;
                vocoder += decoder.vocoder_s;
            }
        }
        report.field("decoder_s", now() - start);
        report.field("encoder_s", encoder);
        report.field("flow_s", flow);
        report.field("source_s", source);
        report.field("vocoder_s", vocoder);
    }
    report.key("chunks");
    write_chunks(speeches);
    report.close();
    std::cout << "\n";
}

} // namespace

int main(int argc, char** argv) try {
    if (argc == 5 && (std::string(argv[1]) == "--language" || std::string(argv[1]) == "--render")) {
        std::ios::sync_with_stdio(false);
        std::cin.tie(nullptr);
        set_threads(std::stoi(argv[3]));
        (std::string(argv[1]) == "--language" ? language : render)(argv[2], std::stoi(argv[4]));
        return 0;
    }
    if (argc < 4)
        throw std::runtime_error("use tools/generate.py to supply model, voice and prompt");
    run(argv[1], argv[2], argv[3], argc, argv);
} catch (const std::exception& e) {

    std::cerr << e.what() << "\n";
    return 1;
}
