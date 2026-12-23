#pragma once
#include "kv-cache.h"
#include "model.h"
#include "vocab.h"
#include <string>

namespace koneko {

// A voice is the KV cache of its speaker vector and reference recording, which every sentence continues.
struct VoicePrompt {
    std::string key; // identifies the model file, the speaker and the ids
    std::vector<float> speaker;
    Ids ids; // the first position is replaced by the speaker vector
};

// Reads the voice from `path`, or computes it and writes it there. "-" keeps no file. Sets `hit` when it was read.
KvCache prepare_voice(Model& model, const VoicePrompt& prompt, const std::string& path, bool& hit);

} // namespace koneko
