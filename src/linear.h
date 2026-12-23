#pragma once
#include "gguf.h"
#include "kernels.h"
#include "pages.h"
#include "mapping.h"

namespace koneko {

// A ternary matrix, packed from the file into the kernels' tiles.
class Linear {
  public:
    Linear(const Tensor&, int in, int out);
    void map(int fd);
    void release_pages() const {
        bits_file_.release_pages();
        scale_file_.release_pages();
    }
    // `count` tiles of output rows from tile `first`, on the calling thread. `y` is the start of the whole product.
    void rows(const Input* x, int batch, float* y, int first, int count) const;

  private:
    int out_, blocks_;
    Mapping bits_file_, scale_file_;
    const Tile* bits_;
    const uint16_t* scale_;
    Pages<Tile> weights_;
    Pages<uint16_t> scales_;
};

} // namespace koneko
