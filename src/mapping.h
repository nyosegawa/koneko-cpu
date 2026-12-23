#pragma once
#include <fcntl.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace koneko {
struct Mapping {
    std::shared_ptr<const char> ptr;
    size_t size = 0;
    const char* get() const { return ptr.get(); }
    void release_pages() const {
#ifdef __linux__
        if (ptr)
            madvise(const_cast<char*>(get()), size, MADV_DONTNEED);
#endif
    }
};

inline Mapping map_readonly(int fd, size_t size, off_t offset = 0) {
    void* p = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, offset);
    if (p == MAP_FAILED)
        throw std::runtime_error("cannot map weights");
    return {{static_cast<const char*>(p), [size](const char* p) { munmap(const_cast<char*>(p), size); }}, size};
}

inline Mapping map_file(const std::string& path, size_t size) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0)
        throw std::runtime_error("cannot open " + path);
    try {
        struct stat st;
        if (fstat(fd, &st) || st.st_size != off_t(size))
            throw std::runtime_error("wrong size for " + path);
        auto result = map_readonly(fd, size);
        close(fd);
        return result;
    } catch (...) {
        close(fd);
        throw;
    }
}

// The server supplies an unlinked temporary file for CPU-specific packed weights.
inline Mapping store_packed(int fd, const void* data, size_t size) {
    off_t page = sysconf(_SC_PAGESIZE);
    off_t at = lseek(fd, 0, SEEK_END);
    off_t start = (at + page - 1) / page * page;
    if (at < 0 || pwrite(fd, data, size, start) != ssize_t(size))
        throw std::runtime_error("cannot write packed weights, check free disk space");
    return map_readonly(fd, size, start);
}
} // namespace koneko
