#include "../tools/audio.h"
#include "clock.h"
using namespace koneko;
using namespace koneko::audio;

int main(int argc, char** argv) try {
    int steps = argc == 6 || argc == 8 ? std::stoi(argv[--argc]) : 1;
    if (argc != 5 && argc != 7)
        throw std::runtime_error("weights threads seed wav [dump noise] [steps]");
    set_threads(std::stoi(argv[2]));
    auto voice = read_voice();
    std::vector<int> ids;
    int id;
    while (std::cin >> id)
        ids.push_back(id);
    double t = now();
    Decoder decoder(argv[1], voice, steps);
    double start = now();
    auto wav = decoder.decode(ids, std::stoi(argv[3]), argc == 7 ? argv[5] : "", argc == 7 ? argv[6] : "");
    std::cout << start - t << " " << decoder.encoder_s << " " << decoder.flow_s << " " << decoder.source_s << " "
              << decoder.vocoder_s << " " << now() - start << "\n";
    write_wav(argv[4], wav);
} catch (const std::exception& e) {

    std::cerr << e.what() << "\n";
    return 1;
}
