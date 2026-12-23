#include "gguf.h"

#include <cstring>
#include <stdexcept>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace koneko {

namespace {

uintptr_t page_size() {
    static const uintptr_t page = (uintptr_t)sysconf(_SC_PAGESIZE);
    return page;
}

enum : uint32_t {
    kU8 = 0,
    kI8,
    kU16,
    kI16,
    kU32,
    kI32,
    kF32,
    kBool,
    kString,
    kArray,
    kU64,
    kI64,
    kF64,
};

class Reader {
  public:
    Reader(const uint8_t* p, size_t n, const std::string& path) : p_(p), n_(n), path_(path) {}

    template <typename T> T get() {
        need(sizeof(T));
        T v;
        std::memcpy(&v, p_ + at_, sizeof(T));
        at_ += sizeof(T);
        return v;
    }

    std::string string() {
        const uint64_t n = get<uint64_t>();
        need(n);
        std::string s(reinterpret_cast<const char*>(p_ + at_), n);
        at_ += n;
        return s;
    }

    size_t at() const { return at_; }

    size_t left() const { return n_ - at_; }

  private:
    void need(size_t n) const {
        if (n > n_ - at_)
            throw std::runtime_error(path_ + ": the file ends inside its header");
    }

    const uint8_t* p_;
    size_t n_, at_ = 0;
    const std::string& path_;
};

bool is_int(uint32_t t) {
    return t <= kI32 || t == kU64 || t == kI64;
}

// The fewest bytes an array item of type `t` takes in the file, a string's length alone; 0 for a type not read.
size_t least_item_bytes(uint32_t t) {
    switch (t) {
    case kU8:
    case kI8:
    case kBool:
        return 1;
    case kU16:
    case kI16:
        return 2;
    case kU32:
    case kI32:
    case kF32:
        return 4;
    case kU64:
    case kI64:
    case kF64:
    case kString:
        return 8;
    }
    return 0;
}

int64_t read_int(Reader& r, uint32_t t) {
    switch (t) {
    case kU8:
        return r.get<uint8_t>();
    case kI8:
        return r.get<int8_t>();
    case kU16:
        return r.get<uint16_t>();
    case kI16:
        return r.get<int16_t>();
    case kU32:
        return r.get<uint32_t>();
    case kI32:
        return r.get<int32_t>();
    case kU64:
        return (int64_t)r.get<uint64_t>();
    case kI64:
        return r.get<int64_t>();
    }
    throw std::runtime_error("not an integer type: " + std::to_string(t));
}

double read_float(Reader& r, uint32_t t) {
    if (t == kF32)
        return r.get<float>();
    if (t == kF64)
        return r.get<double>();
    throw std::runtime_error("not a float type: " + std::to_string(t));
}

Value read_value(Reader& r, uint32_t t) {
    if (t == kU64)
        return r.get<uint64_t>();
    if (is_int(t))
        return read_int(r, t);
    if (t == kF32 || t == kF64)
        return read_float(r, t);
    if (t == kBool)
        return r.get<uint8_t>() != 0;
    if (t == kString)
        return r.string();
    if (t != kArray)
        throw std::runtime_error("unknown value type " + std::to_string(t));
    const uint32_t item = r.get<uint32_t>();
    const uint64_t n = r.get<uint64_t>();
    if (least_item_bytes(item) == 0)
        throw std::runtime_error("unsupported array item type " + std::to_string(item));
    // A count is checked against the bytes left before anything is allocated for it.
    if (n > r.left() / least_item_bytes(item))
        throw std::runtime_error("an array runs past the end of the file");
    if (is_int(item) || item == kBool) {
        std::vector<int64_t> v(n);
        for (auto& x : v)
            x = item == kBool ? r.get<uint8_t>() : read_int(r, item);
        return v;
    }
    if (item == kF32 || item == kF64) {
        std::vector<double> v(n);
        for (auto& x : v)
            x = read_float(r, item);
        return v;
    }
    if (item == kString) {
        std::vector<std::string> v(n);
        for (auto& x : v)
            x = r.string();
        return v;
    }
    throw std::runtime_error("unsupported array item type " + std::to_string(item));
}

size_t tensor_bytes(DType t, int64_t n) {
    if (t == DType::TQ)
        return n / 256 * 68;
    return n * (t == DType::F32 ? 4 : 2);
}

} // namespace

int64_t Tensor::elements() const {
    int64_t n = 1;
    for (int64_t d : ne)
        n *= d;
    return n;
}

const float* Tensor::f32() const {
    if (type != DType::F32)
        throw std::runtime_error(name + " is not F32");
    return static_cast<const float*>(data);
}

const uint16_t* Tensor::f16() const {
    if (type != DType::F16)
        throw std::runtime_error(name + " is not F16");
    return static_cast<const uint16_t*>(data);
}

Gguf::Gguf(const std::string& path) : path_(path) {
    const int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0)
        throw std::runtime_error("cannot open " + path);
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
        close(fd);
        throw std::runtime_error(path + " is not a file with something in it");
    }
    size_ = (size_t)st.st_size;
    map_ = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (map_ == MAP_FAILED) {
        map_ = nullptr;
        throw std::runtime_error("cannot map " + path);
    }
    try {
        parse();
    } catch (...) {
        munmap(map_, size_);
        map_ = nullptr;
        throw;
    }
}

void Gguf::parse() {
    const std::string& path = path_;
    const auto* base = static_cast<const uint8_t*>(map_);
    Reader r(base, size_, path_);
    if (r.get<uint32_t>() != 0x46554747)
        throw std::runtime_error(path + " is not a GGUF file");
    const uint32_t version = r.get<uint32_t>();
    if (version != 3)
        throw std::runtime_error(path + ": GGUF version " + std::to_string(version) + ", not 3");
    const uint64_t n_tensors = r.get<uint64_t>(), n_values = r.get<uint64_t>();
    for (uint64_t i = 0; i < n_values; i++) {
        std::string key = r.string();
        const uint32_t t = r.get<uint32_t>();
        if (!values_.emplace(key, read_value(r, t)).second)
            throw std::runtime_error(path + " has the key " + key + " twice");
    }

    struct Info {
        std::string name;
        std::vector<int64_t> ne;
        uint32_t type;
        uint64_t offset;
    };

    // A tensor's entry takes at least its name's length, its dimensions' count, its type and its offset.
    if (n_tensors > r.left() / 24)
        throw std::runtime_error(path + ": the file ends inside its header");
    std::vector<Info> infos(n_tensors);
    for (Info& info : infos) {
        info.name = r.string();
        const uint32_t dims = r.get<uint32_t>();
        if (dims == 0 || dims > 4)
            throw std::runtime_error(info.name + " has " + std::to_string(dims) + " dimensions, not 1 to 4");
        info.ne.resize(dims);
        // The elements are bounded by the file's size, so that their count and bytes cannot overflow.
        uint64_t elements = 1;
        for (int64_t& d : info.ne) {
            const uint64_t v = r.get<uint64_t>();
            if (v == 0 || v > size_ / elements)
                throw std::runtime_error(info.name + " has more elements than " + path + " holds");
            elements *= v;
            d = (int64_t)v;
        }
        info.type = r.get<uint32_t>();
        info.offset = r.get<uint64_t>();
    }
    const uint64_t alignment = values_.count("general.alignment") ? u64("general.alignment") : 32;
    // GGUF asks for a multiple of 8, which keeps every F32 and F16 tensor aligned to its values.
    if (alignment == 0 || alignment % 8 != 0 || alignment > size_)
        throw std::runtime_error(path + ": general.alignment is " + std::to_string(alignment));
    const size_t data = (r.at() + alignment - 1) / alignment * alignment;
    if (data > size_)
        throw std::runtime_error(path + ": the file ends before its tensors");
    for (Info& info : infos) {
        const auto type = static_cast<DType>(info.type);
        if (type == DType::TQ && info.ne[0] % 256 != 0)
            throw std::runtime_error(info.name + ": incomplete TQ block");
        if (type != DType::F32 && type != DType::F16 && type != DType::TQ) {
            throw std::runtime_error(info.name + ": tensor type " + std::to_string(info.type) + " is not supported");
        }
        if (info.offset % alignment != 0)
            throw std::runtime_error(info.name + " is not aligned in " + path);
        Tensor t{info.name, info.ne, type, nullptr, 0};
        t.bytes = tensor_bytes(type, t.elements());
        if (info.offset > size_ - data || t.bytes > size_ - data - info.offset)
            throw std::runtime_error(info.name + " runs past the end of " + path);
        t.data = base + data + info.offset;
        if (!tensors_.emplace(info.name, std::move(t)).second)
            throw std::runtime_error(path + " has the tensor " + info.name + " twice");
    }
}

Gguf::~Gguf() {
    if (map_)
        munmap(map_, size_);
}

void Gguf::release_pages() const {
#ifdef __linux__
    madvise(map_, size_, MADV_DONTNEED);
#endif
}

void Gguf::read_rows_only(const Tensor& t) const {
    // Muse's btrfs reads 4 MiB around a fault, which for scattered rows is a hundred times what is needed.
    const uintptr_t page = page_size();
    const uintptr_t begin = (uintptr_t)t.data & ~(page - 1);
    const uintptr_t end = ((uintptr_t)t.data + t.bytes + page - 1) & ~(page - 1);
    if (madvise((void*)begin, end - begin, MADV_RANDOM) != 0)
        throw std::runtime_error("cannot advise the pages of " + t.name);
}

const Tensor& Gguf::tensor(const std::string& name) const {
    const auto it = tensors_.find(name);
    if (it == tensors_.end())
        throw std::runtime_error(path_ + " has no tensor " + name);
    return it->second;
}

const Value& Gguf::value(const std::string& key) const {
    const auto it = values_.find(key);
    if (it == values_.end())
        throw std::runtime_error(path_ + " has no key " + key);
    return it->second;
}

uint64_t Gguf::u64(const std::string& key) const {
    const Value& v = value(key);
    if (const auto* u = std::get_if<uint64_t>(&v))
        return *u;
    if (const auto* i = std::get_if<int64_t>(&v); i && *i >= 0)
        return (uint64_t)*i;
    throw std::runtime_error(key + " is not an unsigned integer");
}

double Gguf::f64(const std::string& key) const {
    const Value& v = value(key);
    if (const auto* d = std::get_if<double>(&v))
        return *d;
    throw std::runtime_error(key + " is not a number");
}

const std::string& Gguf::str(const std::string& key) const {
    const Value& v = value(key);
    if (const auto* s = std::get_if<std::string>(&v))
        return *s;
    throw std::runtime_error(key + " is not a string");
}

} // namespace koneko
