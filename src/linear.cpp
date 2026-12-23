#include "linear.h"
#include "parallel.h"
#include <cstring>
#include <stdexcept>

namespace koneko {

Linear::Linear(const Tensor& t, int in, int out) : out_(out), blocks_(in / input_width) {
    if (t.type != DType::TQ || t.ne != std::vector<int64_t>{in, out} || in % 256 || out % tile_rows)
        throw std::runtime_error(t.name + ": expected TQ matrix");
    weights_ = allocate_pages<Tile>(out / tile_rows * blocks_);
    scales_ = allocate_pages<uint16_t>(out * blocks_);
    // A block of the file holds 256 weights of one row: two halves of 32 bytes, then a FP16 scale for each half.
    constexpr int block_bytes = 68, half_bytes = 32;
    const auto* data = static_cast<const uint8_t*>(t.data);
    parallel_for(out / tile_rows, [&](int tile) {
        for (int b = 0; b < blocks_; b++) {
            const int at = tile * blocks_ + b, half = b % 2;
            for (int i = 0; i < tile_rows; i++) {
                const auto* block = data + (size_t(tile * tile_rows + i) * (blocks_ / 2) + b / 2) * block_bytes;
                for (int j = 0; j < 8; j++)
                    std::memcpy(weights_[at].bits[j][i], block + half * half_bytes + 4 * j, 4);
                std::memcpy(&scales_[at * tile_rows + i], block + 2 * half_bytes + 2 * half, 2);
            }
        }
    });
    bits_ = weights_.get();
    scale_ = scales_.get();
}

void Linear::map(int fd) {
    bits_file_ = store_packed(fd, bits_, sizeof(Tile) * (out_ / tile_rows) * blocks_);
    scale_file_ = store_packed(fd, scale_, sizeof(uint16_t) * out_ * blocks_);
    bits_ = reinterpret_cast<const Tile*>(bits_file_.get());
    scale_ = reinterpret_cast<const uint16_t*>(scale_file_.get());
    weights_.reset();
    scales_.reset();
}

void Linear::rows(const Input* x, int batch, float* y, int first, int count) const {
    kernels().multiply(bits_ + first * blocks_, scale_ + first * tile_rows * blocks_, x, blocks_, count,
                       batch, y + first * tile_rows, out_);
}

} // namespace koneko
