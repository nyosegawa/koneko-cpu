#include "kv-cache.h"
#include <algorithm>
#include <utility>

namespace koneko {

void KvCache::resize(int positions) {
    positions_ = positions;
    keys_ = allocate_pages<uint16_t>(at(layers, 0));
    values_ = allocate_pages<uint16_t>(at(layers, 0));
}

void KvCache::grow(int positions, int used) {
    KvCache bigger;
    bigger.resize(positions);
    for (int l = 0; l < layers; l++)
        for (int h = 0; h < heads; h++) {
            std::copy_n(key(l, h), used * head_width, bigger.key(l, h));
            std::copy_n(value(l, h), used * head_width, bigger.value(l, h));
        }
    *this = std::move(bigger);
}

} // namespace koneko
