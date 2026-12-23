#pragma once
#include <cstdint>

namespace koneko {
constexpr int tile_rows = 32, input_width = 128;

// tile_rows output rows by input_width input channels. A row has four consecutive bytes in each of eight groups; a byte
// holds four weights at stride 32. The two halves of 16 rows are adjacent, so that a tile is read in one pass through
// memory. Scales, 32 for each tile, are in the same order.
struct Tile {
    uint8_t bits[8][32][4];
};

// input_width values in int8, spread so that word j + 8 * l goes with plane l of the weights in group j.
struct Input {
    int32_t word[32];
    int32_t correction;
    float scale;
};

struct Kernels {
    const char* name;
    // Ternary matrix product: `tiles` rows of tiles, each `blocks` long, times `batch` inputs.
    void (*multiply)(const Tile*, const uint16_t*, const Input*, int blocks, int tiles, int batch, float*, int stride);
    // The last argument is a multiple of 64.
    float (*dot)(const uint16_t*, const float*, int);
    // The two query heads of one key/value head over the positions of a, then b. A position is 128 FP16 values in
    // keys and in values; q and out hold 2 x 128 values and scratch 2 * (na + nb) + 64.
    void (*attend)(const uint16_t* ka, const uint16_t* va, int na, const uint16_t* kb, const uint16_t* vb, int nb,
                   const float* q, float* out, float* scratch);
    // Blocks of 256 values to int8 with the block's largest magnitude at 127, as the reference does.
    void (*quantize)(const float* x, Input* out, int width);
    // gate = gate * sigmoid(gate) * up, n a multiple of 16.
    void (*swish)(float* gate, const float* up, int n);
    void (*halve)(const float* x, uint16_t* y, int n);
};

const Kernels& kernels();
const Kernels& plain_kernels();
const Kernels& avx512_kernels();
const Kernels& avx2_kernels();
const Kernels& neon_kernels();
const Kernels& dotprod_kernels();
} // namespace koneko
