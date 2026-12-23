// Included by each vector set inside its anonymous namespace. The set supplies vectors of `lanes` 32-bit integers (I)
// and floats (F) and the operations used below. The 32 rows of a tile at once, so that each input word is broadcast
// once for both halves.
template <int N> static void tile(const Tile* w, const uint16_t* d, const Input* x, int blocks, float* y, int stride) {
    // Two dot products start each cycle and one takes four, so that eight must be in flight to keep the pace. One
    // input alone leaves a plane's bits in place (see plane), which needs a chain for each plane. With more inputs
    // the dot products are the limit, and more chains than two cost registers.
    constexpr bool inplace = N == 1;
    constexpr int chains = N == 1 ? 8 : 2;
    for (int i = 0; i < 16; i += lanes) {
        F sum[2][N] = {};
        for (int b = 0; b < blocks; b++) {
            I acc[chains][2][N] = {};
#pragma GCC unroll 8
            for (int j = 0; j < 8; j++) {
                P packed[2];
                for (int g = 0; g < 2; g++)
                    packed[g] = load(&w[b].bits[j][16 * g + i][0]);
#pragma GCC unroll 4
                for (int l = 0; l < 4; l++) {
                    const int c = (4 * j + l) % chains;
                    auto q0 = inplace ? plane(packed[0], l) : unpack(packed[0], l);
                    auto q1 = inplace ? plane(packed[1], l) : unpack(packed[1], l);
                    for (int t = 0; t < N; t++) {
                        I word = broadcast(x[t * blocks + b].word[j + 8 * l]);
                        acc[c][0][t] = product(acc[c][0][t], q0, word);
                        acc[c][1][t] = product(acc[c][1][t], q1, word);
                    }
                }
            }
            for (int g = 0; g < 2; g++) {
                F scale = half_load(d + 32 * b + 16 * g + i);
                for (int t = 0; t < N; t++) {
                    I all = broadcast(x[t * blocks + b].correction);
                    for (int c = 0; c < chains; c++)
                        all = combine(all, inplace ? drop(acc[c][g][t], c % 4) : acc[c][g][t]);
                    sum[g][t] = accumulate(sum[g][t], all, scale, x[t * blocks + b].scale);
                }
            }
        }
        for (int g = 0; g < 2; g++)
            for (int t = 0; t < N; t++)
                store(y + 16 * g + t * stride + i, sum[g][t]);
    }
}

static void multiply(const Tile* w, const uint16_t* d, const Input* x, int blocks, int tiles, int batch, float* y,
                     int stride) {
    for (int p = 0; p < tiles; p++, w += blocks, d += 32 * blocks, y += 32) {
        const Input* in = x;
        float* out = y;
        int left = batch;
        // The weights of a tile stay in the cache for the rest of a long batch.
        for (; left > 4; left -= 4, in += 4 * blocks, out += 4 * stride)
            tile<4>(w, d, in, blocks, out, stride);
        switch (left) {
        case 4:
            tile<4>(w, d, in, blocks, out, stride);
            break;
        case 3:
            tile<3>(w, d, in, blocks, out, stride);
            break;
        case 2:
            tile<2>(w, d, in, blocks, out, stride);
            break;
        case 1:
            tile<1>(w, d, in, blocks, out, stride);
        }
    }
}

// Cephes' expf: about 1 ulp, with the argument kept inside the range of normal results.
static inline F exponential(F x) {
    x = smaller(larger(x, splat(-87.3f)), splat(88.3f));
    F n = rounded(times(x, splat(1.44269504088896341f)));
    x = minus(x, times(n, splat(0.693359375f)));
    x = minus(x, times(n, splat(-2.12194440e-4f)));
    F y = splat(1.9875691500e-4f);
    y = muladd(y, x, splat(1.3981999507e-3f));
    y = muladd(y, x, splat(8.3334519073e-3f));
    y = muladd(y, x, splat(4.1665795894e-2f));
    y = muladd(y, x, splat(1.6666665459e-1f));
    y = muladd(y, x, splat(5.0000001201e-1f));
    y = muladd(y, times(x, x), plus(x, splat(1)));
    return scaled(y, n);
}

constexpr int vectors = 128 / lanes;
#define INLINE static inline __attribute__((always_inline))

INLINE void scores(const uint16_t* k, int n, const F* q0, const F* q1, float* s0, float* s1) {
    const F scale = splat(0.088388347648318440550f); // 1 / sqrt(128)
    for (int j = 0; j < n; j++, k += 128) {
        F a[4], b[4];
        for (int i = 0; i < 4; i++)
            a[i] = b[i] = splat(0);
        for (int i = 0; i < vectors; i++) {
            F x = half_load(k + i * lanes);
            a[i % 4] = muladd(x, q0[i], a[i % 4]);
            b[i % 4] = muladd(x, q1[i], b[i % 4]);
        }
        s0[j] = total(times(plus(plus(a[0], a[1]), plus(a[2], a[3])), scale));
        s1[j] = total(times(plus(plus(b[0], b[1]), plus(b[2], b[3])), scale));
    }
}

INLINE void mix(const uint16_t* v, int n, const float* p0, const float* p1, F w0, F w1, F* o0, F* o1) {
    for (int j = 0; j < n; j++, v += 128) {
        F a = times(splat(p0[j]), w0), b = times(splat(p1[j]), w1);
        for (int i = 0; i < vectors; i++) {
            F x = half_load(v + i * lanes);
            o0[i] = muladd(x, a, o0[i]);
            o1[i] = muladd(x, b, o1[i]);
        }
    }
}

// Turns n scores into unnormalized weights in place and returns the reciprocal of their sum.
static inline F soften(float* s, int n) {
    float peak = s[0];
    for (int j = 1; j < n; j++)
        peak = s[j] > peak ? s[j] : peak;
    for (int j = n; j % lanes; j++)
        s[j] = peak;
    for (int j = 0; j < n; j += lanes)
        store(s + j, exponential(minus(floats(s + j), splat(peak))));
    for (int j = n; j % lanes; j++)
        s[j] = 0;
    F sum = splat(0);
    for (int j = 0; j < n; j += lanes)
        sum = plus(sum, floats(s + j));
    return over(splat(1), splat(total(sum)));
}

static void attend(const uint16_t* ka, const uint16_t* va, int na, const uint16_t* kb, const uint16_t* vb, int nb,
                   const float* q, float* out, float* scratch) {
    const int n = na + nb;
    float *s0 = scratch, *s1 = scratch + n + 32;
    F q0[vectors], q1[vectors], o0[vectors], o1[vectors];
    for (int i = 0; i < vectors; i++) {
        q0[i] = floats(q + i * lanes);
        q1[i] = floats(q + 128 + i * lanes);
        o0[i] = o1[i] = splat(0);
    }
    scores(ka, na, q0, q1, s0, s1);
    scores(kb, nb, q0, q1, s0 + na, s1 + na);
    F w0 = soften(s0, n), w1 = soften(s1, n);
    mix(va, na, s0, s1, w0, w1, o0, o1);
    mix(vb, nb, s0 + na, s1 + na, w0, w1, o0, o1);
    for (int i = 0; i < vectors; i++) {
        store(out + i * lanes, o0[i]);
        store(out + 128 + i * lanes, o1[i]);
    }
}

static void quantize(const float* x, Input* out, int width) {
    for (int start = 0; start < width; start += 256) {
        const float* p = x + start;
        F hi = floats(p), lo = hi;
        for (int j = lanes; j < 256; j += lanes) {
            hi = larger(hi, floats(p + j));
            lo = smaller(lo, floats(p + j));
        }
        float h[lanes], l[lanes], top = 0, bottom = 0;
        store(h, hi);
        store(l, lo);
        for (int i = 0; i < lanes; i++) {
            top = h[i] > top ? h[i] : top;
            bottom = l[i] < bottom ? l[i] : bottom;
        }
        // The reference keeps the sign of the first value that has the largest magnitude.
        float peak = top > -bottom ? top : bottom;
        if (top == -bottom)
            for (int j = 0; j < 256; j++)
                if (p[j] == top || p[j] == bottom) {
                    peak = p[j];
                    break;
                }
        float inv = peak ? -127.f / peak : 0;
        for (int g = 0; g < 2; g++) {
            auto& a = *out++;
            a.scale = peak ? 1 / inv : 0;
            auto bytes = reinterpret_cast<int8_t*>(a.word);
            for (int j = 0; j < 128; j += lanes) {
                F v = times(splat(inv), floats(p + 128 * g + j));
                store_bytes(bytes + j, nearest(smaller(larger(v, splat(-127)), splat(127))));
            }
            int sum = 0;
            for (int j = 0; j < 128; j++)
                sum += bytes[j];
            a.correction = -sum;
        }
    }
}

static void swish(float* gate, const float* up, int n) {
    for (int j = 0; j < n; j += lanes) {
        F x = floats(gate + j);
        F y = over(x, plus(splat(1), exponential(minus(splat(0), x))));
        store(gate + j, times(y, floats(up + j)));
    }
}

static void halve(const float* x, uint16_t* y, int n) {
    for (int j = 0; j < n; j += lanes)
        half_store(y + j, floats(x + j));
}
