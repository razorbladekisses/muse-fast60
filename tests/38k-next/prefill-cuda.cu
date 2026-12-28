#include <cuda_runtime.h>

#include "muse-38f-prefill.cuh"
#include "muse-38f-prefill-iq2.cuh"
#include "muse-38f-prefill-q4.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
constexpr int k = 1024;
constexpr int m = 64;
constexpr int stride = m + 7;
constexpr int capacity = 513;
constexpr int tokens_per_tile = muse38kn::prefill::tokens_128_tile;

void check_cuda(cudaError_t status, const char * operation) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
        std::exit(1);
    }
}

template<typename T>
class device_array {
public:
    explicit device_array(size_t elements) : count(elements) {
        check_cuda(cudaMalloc(&ptr, count * sizeof(T)), "allocate");
    }

    ~device_array() {
        check_cuda(cudaFree(ptr), "release");
    }

    device_array(const device_array &) = delete;
    device_array & operator=(const device_array &) = delete;

    void upload(const std::vector<T> & values) {
        if (values.size() != count) std::abort();
        check_cuda(cudaMemcpy(ptr, values.data(), count * sizeof(T), cudaMemcpyHostToDevice), "upload");
    }

    std::vector<T> download() const {
        std::vector<T> out(count);
        check_cuda(cudaMemcpy(out.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost), "download");
        return out;
    }

    T * ptr = nullptr;
    const size_t count;
};

uint32_t next(uint32_t & state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

template<int Kind>
std::vector<uint32_t> weights() {
    constexpr int words = Kind == 3 ? 440 : Kind == 4 ? 576 : Kind == 5 ? 328 : 392;
    constexpr int half_words = Kind == 4 ? 16 : 8;
    std::vector<uint32_t> out(size_t(words) * (k/256) * (m/16));
    uint32_t seed = 0xbfdab901u;
    for (size_t i = 0; i < out.size(); ++i) {
        const uint32_t value = next(seed);
        out[i] = i % words < half_words ? 0x24002400u | (value & 0x03ff03ffu) : value;
    }
    return out;
}

std::vector<float> activation(int n, bool integer) {
    std::vector<float> out(size_t(n) * k);
    constexpr int patterns[4][4] = {{1,1,1,1},{1,-1,1,-1},{1,1,-1,-1},{1,-1,-1,1}};
    uint32_t seed = 0x8136d103u;
    for (int row = 0; row < n; ++row) {
        for (int col = 0; col < k; ++col) {
            if ((row + col/32) % 17 == 0) continue;
            const uint32_t value = next(seed);
            out[row*k + col] = integer ? float(patterns[(row + col/4) % 4][col % 4]) :
                                        float(int(value & 65535u) - 32768) / 32768.0f;
        }
    }
    return out;
}

void compare(const char * label, const std::vector<float> & before, const std::vector<float> & after,
             int n, double tolerance) {
    double err = 0.0;
    double power = 0.0;
    for (size_t i = 0; i < before.size(); ++i) {
        if (i / stride >= size_t(n) || i % stride >= m) {
            uint32_t actual, expected;
            std::memcpy(&actual, &after[i], sizeof(actual));
            std::memcpy(&expected, &before[i], sizeof(expected));
            if (actual != 0xa5a5a5a5u || actual != expected) {
                std::fprintf(stderr, "%s overwrote padding element %zu\n", label, i);
                std::exit(2);
            }
            continue;
        }
        const double diff = double(before[i]) - double(after[i]);
        if (!std::isfinite(before[i]) || !std::isfinite(after[i]) ||
                (tolerance == 0.0 && std::memcmp(&before[i], &after[i], sizeof(float)) != 0)) {
            std::fprintf(stderr, "%s differs at token %zu output %zu: %.9g vs %.9g\n",
                         label, i/stride, i%stride, before[i], after[i]);
            std::exit(3);
        }
        err += diff * diff;
        power += double(before[i]) * double(before[i]);
    }
    const double relative = std::sqrt(err / power);
    if (!(power > 0.0 && relative <= tolerance)) {
        std::fprintf(stderr, "%s relative L2 %.8g exceeds %.8g\n", label, relative, tolerance);
        std::exit(4);
    }
}

template<int Kind>
void verify(int n, bool integer = false) {
    constexpr bool xx = Kind == 7;
    constexpr bool aff = Kind == 4;
    const auto weight_data = weights<Kind>();
    device_array<uint32_t> w(weight_data.size());
    device_array<uint32_t> act(size_t(n / 64) * (k / 256) * 8 * 576);
    device_array<float> input(size_t(n) * k), original(size_t(capacity) * stride), wide(size_t(capacity) * stride);
    w.upload(weight_data);
    input.upload(activation(n, integer));
    check_cuda(cudaMemset(original.ptr, 0xa5, original.count * sizeof(float)), "baseline padding");
    check_cuda(cudaMemset(wide.ptr, 0xa5, wide.count * sizeof(float)), "wide padding");
    const dim3 act_grid(n, k / 256);
    const dim3 base_grid(n / 64, m / 16);
    const dim3 wide_grid(n / tokens_per_tile, m / 16);
    muse_iq::act64<float, xx, aff><<<act_grid, 64>>>(input.ptr, act.ptr, k, n, k);
    if constexpr (Kind == 5) {
        muse_38f::prefill_iq2<<<base_grid, 64>>>(w.ptr, act.ptr, original.ptr, k, n, stride);
        muse_38f::prefill_iq2_wide<<<wide_grid, tokens_per_tile>>>(w.ptr, act.ptr, wide.ptr, k, n, stride);
    } else if constexpr (aff) {
        constexpr int words_128 = 2 * (k / 256) * 8 * 576;
        for (int start = 0; start < n; start += 128) {
            muse_38f::prefill_q4(w.ptr, act.ptr + start/128 * words_128, original.ptr + start*stride,
                                k, m, 128, stride, nullptr);
        }
        muse_38f::prefill_q4(w.ptr, act.ptr, wide.ptr, k, m, n, stride, nullptr);
    } else {
        muse_38f::prefill<xx><<<base_grid, 64>>>(w.ptr, act.ptr, original.ptr, k, n, stride);
        muse_38f::prefill_iq3_wide<xx, false><<<wide_grid, tokens_per_tile>>>(
            w.ptr, act.ptr, wide.ptr, k, n, stride);
    }
    check_cuda(cudaGetLastError(), "wide projection");
    const auto base = original.download();
    compare("wide and 64/128-token tiles", base, wide.download(), n, 0.0);
    if constexpr (!aff && Kind != 5) {
        muse_iq::act64<float, xx, false, false, true><<<act_grid, 64>>>(input.ptr, act.ptr, k, n, k);
        muse_38f::prefill_iq3_wide<xx, true><<<wide_grid, tokens_per_tile>>>(
            w.ptr, act.ptr, wide.ptr, k, n, stride);
        check_cuda(cudaGetLastError(), "rotated projection");
        compare("rotated and unrotated", base, wide.download(), n, integer ? 3e-6 : 0.02);
    }
}

} // namespace

int main() {
    cudaDeviceProp props{};
    check_cuda(cudaGetDeviceProperties(&props, 0), "device");
    if (props.major != 8 || props.minor != 6) {
        std::fputs("This fixture requires SM86\n", stderr);
        return 2;
    }
    for (int n : {256, 512}) {
        verify<3>(n);
        verify<3>(n, true);
        verify<7>(n);
        verify<7>(n, true);
        verify<5>(n);
        verify<4>(n);
    }
    std::puts("Wide IQ2/IQ3/Q4 projection and rotated INT8 IQ3 parity passed");
}
