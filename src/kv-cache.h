#pragma once
#include "pages.h"
#include <cstddef>
#include <cstdint>

namespace koneko {

// The keys and values of one sequence as FP16. They are kept apart, and each head's positions are contiguous, because
// a row reads every earlier key of a head and then every value.
class KvCache {
  public:
    static constexpr int layers = 28, heads = 8, head_width = 128;

    void resize(int positions);
    // Makes room for `positions` and keeps the first `used`.
    void grow(int positions, int used);

    int size() const { return positions_; }

    uint16_t* key(int layer, int head) const { return keys_.get() + at(layer, head); }

    uint16_t* value(int layer, int head) const { return values_.get() + at(layer, head); }

    // The whole of the keys, or of the values, for a file.
    char* key_bytes() const { return reinterpret_cast<char*>(keys_.get()); }

    char* value_bytes() const { return reinterpret_cast<char*>(values_.get()); }

    size_t bytes() const { return at(layers, 0) * sizeof(uint16_t); }

  private:
    size_t at(int layer, int head) const { return (size_t(layer) * heads + head) * positions_ * head_width; }

    Pages<uint16_t> keys_, values_;
    int positions_ = 0;
};

} // namespace koneko
