#pragma once
#include <vector>

namespace koneko {

using Ids = std::vector<int>;

constexpr int vocab_size = 158241;
// Everything the model can say starts here: the markers, then the speech codes. The output layer covers only these.
constexpr int first_output = 151669, output_size = vocab_size - first_output;
constexpr int first_speech = 151675, speech_codes = 6561;
constexpr int silence = first_speech + 4299;
constexpr int end_of_text = 151670, end_of_speech = 151674;

inline bool is_speech(int id) {
    return id >= first_speech && id < first_speech + speech_codes;
}

// The codes of silence and of near silence.
inline bool is_quiet(int id) {
    const int code = id - first_speech;
    return id == silence || code == 4218 || code == 2031 || code == 2112 || code == 3648 || code == 3894 || code == 3975;
}

inline bool is_end(int id) {
    return id == end_of_text || id == end_of_speech;
}

} // namespace koneko
