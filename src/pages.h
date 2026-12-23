#pragma once

#include <cstddef>
#include <memory>

namespace koneko {

struct PagesFree {
    size_t bytes = 0;
    void operator()(void* p) const;
};

// Memory of allocate_pages().
template <typename T> using Pages = std::unique_ptr<T[], PagesFree>;

void* allocate_page_bytes(size_t bytes);

// n values, left uninitialized. An allocation of a huge page (2 MiB) or more is mapped on its own, aligned to huge
// pages, and asks the kernel for them.
template <typename T> Pages<T> allocate_pages(size_t n) {
    return Pages<T>(static_cast<T*>(allocate_page_bytes(n * sizeof(T))), PagesFree{n * sizeof(T)});
}

} // namespace koneko
