#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <variant>
#include <vector>

namespace koneko {

enum class DType : uint32_t { F32 = 0, F16 = 1, TQ = 43 };

struct Tensor {
    std::string name;
    std::vector<int64_t> ne; // ne[0] varies fastest, as ggml writes it
    DType type;
    const void* data;
    size_t bytes;

    int64_t elements() const;
    const float* f32() const;
    const uint16_t* f16() const;
};

using Value = std::variant<uint64_t, int64_t, double, bool, std::string, std::vector<int64_t>, std::vector<double>,
                           std::vector<std::string>>;

class Gguf {
  public:
    explicit Gguf(const std::string& path);
    ~Gguf();
    Gguf(const Gguf&) = delete;
    Gguf& operator=(const Gguf&) = delete;

    const Tensor& tensor(const std::string& name) const;
    uint64_t u64(const std::string& key) const;
    double f64(const std::string& key) const;
    const std::string& str(const std::string& key) const;

    void release_pages() const;
    // Has a fault in the tensor read only its own pages from the file, for a tensor read a few rows at a time.
    void read_rows_only(const Tensor& t) const;

  private:
    void parse();
    const Value& value(const std::string& key) const;

    std::string path_;
    void* map_ = nullptr;
    size_t size_ = 0;
    std::map<std::string, Value> values_;
    std::map<std::string, Tensor> tensors_;
};

} // namespace koneko
