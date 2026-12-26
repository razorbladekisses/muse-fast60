#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "muse-38f.cuh"

namespace {

constexpr size_t activation_group_words = 576;
constexpr uint32_t unwritten = 0x7fc12345u;
constexpr int max_tokens = 128;

void check_cuda(cudaError_t status, const char *operation) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s failed: %s\n", operation, cudaGetErrorString(status));
        std::exit(1);
    }
}

template<class T>
class device_array {
public:
    explicit device_array(size_t count) : size(count) {
        check_cuda(cudaMalloc(&data, size * sizeof(T)), "cudaMalloc");
    }
    ~device_array() { check_cuda(cudaFree(data), "cudaFree"); }
    device_array(const device_array &) = delete;
    device_array &operator=(const device_array &) = delete;

    void copy_from(const std::vector<T> &host) {
        if (host.size() != size) std::abort();
        check_cuda(cudaMemcpy(data, host.data(), size * sizeof(T), cudaMemcpyHostToDevice), "input copy");
    }

    T *data = nullptr;
    const size_t size;
};

uint32_t random_bits(uint32_t &state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

template<int Kind>
std::vector<uint32_t> weights(int k, int m, uint32_t seed) {
    static_assert(Kind == 3 || Kind == 5 || Kind == 7);
    constexpr size_t words = Kind == 3 ? 440 : Kind == 5 ? 328 : 392;
    std::vector<uint32_t> host(words * size_t(m / 16) * (k / 256));
    for (size_t i = 0; i < host.size(); ++i) {
        const uint32_t bits = random_bits(seed);
        // The first eight words store positive finite half-precision scales.
        host[i] = i % words < 8 ? (0x24002400u | (bits & 0x03ff03ffu)) : bits;
    }
    return host;
}

std::vector<float> input_values(int k, int stride, uint32_t seed) {
    std::vector<float> host(size_t(max_tokens) * stride, 3.25f);
    for (int row = 0; row < max_tokens; ++row) {
        for (int col = 0; col < k; ++col) {
            const int mantissa = int(random_bits(seed) & 0xffffu) - 32768;
            // Include blocks with a zero activation scale.
            host[row * stride + col] = (col / 32 + row) % 17 ? float(mantissa) / 16384.0f : 0.0f;
        }
    }
    return host;
}

__global__ void set_unwritten(float *output, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) output[i] = __uint_as_float(unwritten);
}

void reset(device_array<float> &output) {
    constexpr int threads = 128;
    int count = int(output.size);
    set_unwritten<<<(count + threads - 1) / threads, threads>>>(output.data, count);
    check_cuda(cudaGetLastError(), "output initialization");
}

void compare(const char *label, const device_array<float> &actual, const device_array<float> &expected,
             int m, int n, int stride) {
    if (actual.size != expected.size || actual.size % stride) std::abort();
    check_cuda(cudaGetLastError(), label);
    std::vector<uint32_t> lhs(actual.size), rhs(expected.size);
    check_cuda(cudaMemcpy(lhs.data(), actual.data, actual.size * sizeof(uint32_t), cudaMemcpyDeviceToHost), label);
    check_cuda(cudaMemcpy(rhs.data(), expected.data, expected.size * sizeof(uint32_t), cudaMemcpyDeviceToHost), label);
    for (size_t i = 0; i < lhs.size(); ++i) {
        const bool used = i / stride < size_t(n) && i % stride < size_t(m);
        const bool ok = used ? (lhs[i] == rhs[i] && (rhs[i] & 0x7f800000u) != 0x7f800000u)
                             : (lhs[i] == unwritten && rhs[i] == unwritten);
        if (!ok) {
            std::fprintf(stderr, "%s failed at width %d, token %zu, channel %zu: %08x vs %08x\n",
                         label, n, i / stride, i % stride, lhs[i], rhs[i]);
            std::exit(2);
        }
    }
}

template<int Kind, int Warps, int Panels>
void reference(const uint32_t *w, const uint32_t *x, float *y, int k, int m, int n, int stride) {
    const dim3 grid(m / 16);
    constexpr int threads = 32 * Warps;
    if constexpr (Kind == 3 && Panels == 1) {
        muse_iq::iq3<Warps, 1, 1, true><<<grid, threads>>>(w, x, y, k, n, stride);
    } else if constexpr (Kind == 3) {
        muse_iq::iq3<Warps, 2, 1><<<grid, threads>>>(w, x, y, k, n, stride);
    } else if constexpr (Kind == 5) {
        muse_iq::iq2mma<Warps, Panels, 4, true><<<grid, threads>>>(w, x, y, k, n, stride);
    } else {
        static_assert(Kind == 7);
        muse_iq::ixx<Warps, Panels, 0, Panels == 1><<<grid, threads>>>(w, x, y, k, n, stride);
    }
    check_cuda(cudaGetLastError(), "legacy projection");
}

void compare_packed(const char *label, const uint32_t *actual, const uint32_t *expected, int k, int n) {
    check_cuda(cudaGetLastError(), label);
    const int panels = (n + 7) / 8;
    const size_t groups = size_t(k / 256);
    const size_t words = panels * groups * activation_group_words;
    std::vector<uint32_t> lhs(words), rhs(words);
    check_cuda(cudaMemcpy(lhs.data(), actual, words * sizeof(uint32_t), cudaMemcpyDeviceToHost), label);
    check_cuda(cudaMemcpy(rhs.data(), expected, words * sizeof(uint32_t), cudaMemcpyDeviceToHost), label);
    for (int panel = 0; panel < panels; ++panel) {
        for (size_t group = 0; group < groups; ++group) {
            for (size_t word = 0; word < activation_group_words; ++word) {
                const size_t old_index = (panel * groups + group) * activation_group_words + word;
                const size_t new_index = panels == 1 ? old_index :
                    group * (2 * activation_group_words) + 4 * (word / 2) + 2 * panel + word % 2;
                if (lhs[new_index] != rhs[old_index]) {
                    std::fprintf(stderr, "%s failed at panel %d, group %zu, word %zu: %08x vs %08x\n",
                                 label, panel, group, word, lhs[new_index], rhs[old_index]);
                    std::exit(2);
                }
            }
        }
    }
}

template<bool XX, bool Gated, bool Sigmoid>
void pack_inputs(const float *x, const float *up, uint32_t *packed, uint32_t *expected,
                 int k, int n, int input_stride) {
    const int panels = (n + 7) / 8;
    muse_38f::pack(x, up, packed, nullptr, k, n, input_stride, XX, Sigmoid, nullptr);
    muse_iq::act<float, false, XX, Gated, Sigmoid><<<dim3(panels * 8, k / 256), 64>>>(
        x, expected, k, n, input_stride, up);
    compare_packed("packed activation", packed, expected, k, n);
}

template<int Kind, int K, int M>
void standalone() {
    constexpr int input_stride = K + 16;
    constexpr int output_stride = M + 12;
    constexpr size_t words = 2 * (K / 256) * activation_group_words;
    constexpr bool xx = Kind == 7;
    const auto host_w = weights<Kind>(K, M, Kind + K);
    device_array<uint32_t> w(host_w.size()), packed(words), old_packed(words);
    w.copy_from(host_w);
    const auto input = input_values(K, input_stride, 2857);
    device_array<float> x(input.size()), up(input.size());
    x.copy_from(input);
    up.copy_from(input_values(K, input_stride, 4889));
    device_array<float> y(17 * output_stride), old_y(y.size);
    for (int n = 2; n <= 16; ++n) {
        reset(y);
        reset(old_y);
        if constexpr (K == 19968) {
            pack_inputs<xx, true, false>(x.data, up.data, packed.data, old_packed.data, K, n, input_stride);
        } else if constexpr (K == 4096) {
            pack_inputs<xx, true, true>(x.data, up.data, packed.data, old_packed.data, K, n, input_stride);
        } else {
            pack_inputs<xx, false, false>(x.data, nullptr, packed.data, old_packed.data, K, n, input_stride);
        }
        muse_38f::project(Kind, w.data, packed.data, y.data, K, M, n, output_stride, nullptr);
        if constexpr (Kind == 5 && K == 4096) {
            muse_iq::iq2mma<1, 1, 16><<<dim3(M / 16, (n + 7) / 8), 32>>>(
                w.data, old_packed.data, old_y.data, K, n, output_stride);
        } else if (n <= 8) {
            reference<Kind, (M == 19968 ? 2 : 4), 1>(w.data, old_packed.data, old_y.data, K, M, n, output_stride);
        } else if constexpr (Kind == 5 && K == 19968) {
            muse_iq::iq2mma<1, 1, 16><<<dim3(M / 16, 2), 32>>>(
                w.data, old_packed.data, old_y.data, K, n, output_stride);
        } else {
            constexpr int warps = M == 19968 ? (Kind == 5 ? 1 : 2) : 4;
            reference<Kind, warps, 2>(w.data, old_packed.data, old_y.data, K, M, n, output_stride);
        }
        compare("standalone projection", y, old_y, M, n, output_stride);
    }
    std::printf("Standalone kind %d, %d x %d passed\n", Kind, K, M);
}

constexpr int pair_k = 6656;
constexpr int pair_m = 19968;

template<int Kind>
void pair_reference(const uint32_t *w, const uint32_t *x, float *y, int n) {
    if (n <= 8) {
        reference<Kind, 2, 1>(w, x, y, pair_k, pair_m, n, pair_m);
    } else {
        reference<Kind, Kind == 5 ? 1 : 2, 2>(w, x, y, pair_k, pair_m, n, pair_m);
    }
}

struct pair_test {
    const uint32_t *packed;
    const uint32_t *xx;
    const uint32_t *old_packed;
    const uint32_t *old_xx;
    device_array<float> &y0;
    device_array<float> &y1;
    device_array<float> &ref;
    int n;

    template<int First, int Second>
    void run(const uint32_t *w0, const uint32_t *w1) const {
        reset(y0);
        reset(y1);
        muse_38f::pair(First, Second, w0, w1, First == 7 ? xx : packed, Second == 7 ? xx : packed,
                       y0.data, y1.data, n, nullptr);
        reset(ref);
        pair_reference<First>(w0, First == 7 ? old_xx : old_packed, ref.data, n);
        compare("paired first projection", y0, ref, pair_m, n, pair_m);
        reset(ref);
        pair_reference<Second>(w1, Second == 7 ? old_xx : old_packed, ref.data, n);
        compare("paired second projection", y1, ref, pair_m, n, pair_m);
    }
};

void pair_tests() {
    constexpr size_t words = 2 * (pair_k / 256) * activation_group_words;
    const auto input = input_values(pair_k, pair_k, 8837);
    const auto host3 = weights<3>(pair_k, pair_m, 314);
    const auto host5 = weights<5>(pair_k, pair_m, 516);
    const auto host7 = weights<7>(pair_k, pair_m, 718);
    device_array<uint32_t> w3(host3.size()), w5(host5.size()), w7(host7.size());
    device_array<uint32_t> other3(host3.size()), other5(host5.size()), other7(host7.size());
    w3.copy_from(host3);
    w5.copy_from(host5);
    w7.copy_from(host7);
    other3.copy_from(weights<3>(pair_k, pair_m, 3814));
    other5.copy_from(weights<5>(pair_k, pair_m, 8516));
    other7.copy_from(weights<7>(pair_k, pair_m, 8718));
    device_array<float> x(input.size()), y0(17 * pair_m), y1(y0.size), ref(y0.size);
    x.copy_from(input);
    device_array<uint32_t> packed(words), xx(words), expected(words), expected_xx(words);
    for (int n = 2; n <= 16; ++n) {
        const int panels = (n + 7) / 8;
        const dim3 grid(panels * 8, pair_k / 256);
        muse_38f::pack(x.data, nullptr, packed.data, xx.data, pair_k, n, pair_k, false, false, nullptr);
        muse_iq::act<float><<<grid, 64>>>(x.data, expected.data, pair_k, n, pair_k);
        muse_iq::act<float, false, true><<<grid, 64>>>(x.data, expected_xx.data, pair_k, n, pair_k);
        compare_packed("paired ordinary activation", packed.data, expected.data, pair_k, n);
        compare_packed("paired IQ3_XXS activation", xx.data, expected_xx.data, pair_k, n);
        const pair_test trial{packed.data, xx.data, expected.data, expected_xx.data, y0, y1, ref, n};
        trial.run<3, 5>(w3.data, w5.data);
        trial.run<5, 3>(w5.data, w3.data);
        trial.run<3, 7>(w3.data, w7.data);
        trial.run<7, 3>(w7.data, w3.data);
        trial.run<5, 7>(w5.data, w7.data);
        trial.run<7, 5>(w7.data, w5.data);
        trial.run<3, 3>(w3.data, other3.data);
        trial.run<5, 5>(w5.data, other5.data);
        trial.run<7, 7>(w7.data, other7.data);
    }
    std::printf("All ordered gate and up pairs passed\n");
}

template<bool XX, int K, int M>
void prefill_tests() {
    constexpr int output_stride = M + 8;
    const auto host_w = weights<XX ? 7 : 3>(K, M, 31489);
    const auto input = input_values(K, K, 14653);
    device_array<uint32_t> w(host_w.size()), packed(16 * (K / 256) * activation_group_words);
    w.copy_from(host_w);
    device_array<float> x(input.size()), y((max_tokens + 1) * output_stride), expected(y.size);
    x.copy_from(input);
    for (int n : {64, 128}) {
        muse_iq::act64<float, XX><<<dim3(n, K / 256), 64>>>(x.data, packed.data, K, n, K);
        reset(y);
        reset(expected);
        const dim3 grid(n / 64, M / 16);
        muse_38f::prefill<XX><<<grid, muse_38f::prefill_threads>>>(
            w.data, packed.data, y.data, K, n, output_stride);
        muse_iq::iqpair<1, 12, XX><<<grid, 32>>>(
            w.data, packed.data, expected.data, K, n, output_stride, true);
        compare("prefill", y, expected, M, n, output_stride);
    }
    std::printf("Prefill %s, %d x %d passed\n", XX ? "IQ3_XXS" : "IQ3_S", K, M);
}

} // namespace

int main() {
    int count = 0;
    check_cuda(cudaGetDeviceCount(&count), "device enumeration");
    int device = -1;
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp props{};
        check_cuda(cudaGetDeviceProperties(&props, i), "device properties");
        if (props.major == 8 && props.minor == 6) {
            device = i;
            break;
        }
    }
    if (device < 0) {
        std::fprintf(stderr, "An SM86 test device is required\n");
        return 1;
    }
    check_cuda(cudaSetDevice(device), "device selection");
    standalone<3, 6656, 19968>();
    standalone<5, 6656, 19968>();
    standalone<7, 6656, 19968>();
    standalone<3, 6656, 4096>();
    standalone<5, 6656, 4096>();
    standalone<7, 6656, 4096>();
    standalone<3, 19968, 6656>();
    standalone<5, 19968, 6656>();
    standalone<7, 19968, 6656>();
    standalone<3, 4096, 6656>();
    standalone<5, 4096, 6656>();
    standalone<7, 4096, 6656>();
    pair_tests();
    prefill_tests<false, 6656, 19968>();
    prefill_tests<true, 6656, 19968>();
    prefill_tests<false, 4096, 6656>();
    prefill_tests<true, 4096, 6656>();
    prefill_tests<false, 6656, 4096>();
    prefill_tests<true, 6656, 4096>();
    prefill_tests<false, 19968, 6656>();
    prefill_tests<true, 19968, 6656>();
}
