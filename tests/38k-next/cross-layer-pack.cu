#include "ggml/src/ggml-cuda/muse-38kn-cross-layer.cuh"
#include "ggml/src/ggml-cuda/iq-gpu.cuh"
#include "ggml/src/ggml-cuda/muse-38f-q4.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
using namespace muse38kn::cross_layer;

void require(bool pass, const char * message) {
    if (!pass) {
        std::fprintf(stderr, "Cross-layer packing fixture: %s\n", message);
        std::exit(1);
    }
}

void check(cudaError_t status) {
    require(status == cudaSuccess, cudaGetErrorString(status));
}

template<class T>
struct device {
    T * ptr = nullptr;
    size_t n;

    explicit device(size_t count) : n(count) {
        check(cudaMalloc(&ptr, n*sizeof(T)));
    }

    ~device() {
        check(cudaFree(ptr));
    }

    void set(const std::vector<T> & src) {
        require(src.size() == n, "fixture input size");
        check(cudaMemcpy(ptr, src.data(), n*sizeof(T), cudaMemcpyHostToDevice));
    }

    std::vector<T> get() {
        std::vector<T> dst(n);
        check(cudaMemcpy(dst.data(), ptr, n*sizeof(T), cudaMemcpyDeviceToHost));
        return dst;
    }
};

std::vector<float4> values(int tokens, int seed, bool zero_group) {
    std::vector<float4> v(size_t(tokens) * (width / 4));
    uint32_t sample = 0xa12cad1u ^ uint32_t(seed);
    auto value = [&sample] {
        sample ^= sample << 13;
        sample ^= sample >> 17;
        sample ^= sample << 5;
        return float(int(sample & 4095u) - 2047) / 1024.0f;
    };
    for (size_t i = 0; i < v.size(); ++i) {
        v[i] = make_float4(value(), value(), value(), value());
        if (zero_group && (i/8)%11 == 0) {
            v[i] = make_float4(0.f, -0.f, 0.f, -0.f);
        }
    }
    return v;
}

template<int Kind>
void run(int tokens) {
    constexpr float eps = 1e-5f;
    constexpr float eps2 = 7e-6f;
    const size_t n = size_t(tokens) * (width/4);
    device<float4> x(n), w(width/4), residual(n), w2(width/4);
    device<float4> ref_sum(n), ref_norm(n), sum(n), norm(n);
    device<uint32_t> ref_pack(packed_words(tokens)), packed(packed_words(tokens));
    x.set(values(tokens, 1, false));
    w.set(values(1, 2, false));
    residual.set(values(tokens, 3, false));
    w2.set(values(1, 4, true));
    check(cudaMemset(ref_pack.ptr, 0xc5, ref_pack.n*sizeof(uint32_t)));
    check(cudaMemset(packed.ptr, 0x4d, packed.n*sizeof(uint32_t)));
    norm_pair<><<<tokens, 1024>>>(x.ptr, w.ptr, residual.ptr, w2.ptr, ref_sum.ptr, ref_norm.ptr,
                                 eps, eps2, width);
    check(cudaGetLastError());
    if constexpr (Kind == 4) {
        muse_38f::pack_q4(reinterpret_cast<float *>(ref_norm.ptr), nullptr, ref_pack.ptr,
                         width, tokens, width, false, nullptr);
    } else if (tokens <= 8) {
        muse_iq::act<float, false, Kind == 7><<<dim3(8, width/256), 64>>>(
            reinterpret_cast<float *>(ref_norm.ptr), ref_pack.ptr, width, tokens, width);
    } else {
        muse_iq::act<float, false, Kind == 7, false, false, false, true><<<dim3(16, width/256), 64>>>(
            reinterpret_cast<float *>(ref_norm.ptr), ref_pack.ptr, width, tokens, width);
    }
    check(cudaGetLastError());
    if (tokens <= 8) {
        norm_pair<Kind, false><<<tokens, 1024>>>(x.ptr, w.ptr, residual.ptr, w2.ptr, sum.ptr,
                                                norm.ptr, eps, eps2, width, packed.ptr);
    } else {
        norm_pair<Kind, true><<<tokens, 1024>>>(x.ptr, w.ptr, residual.ptr, w2.ptr, sum.ptr,
                                               norm.ptr, eps, eps2, width, packed.ptr);
    }
    check(cudaDeviceSynchronize());
    const auto expected_sum = ref_sum.get();
    const auto actual_sum = sum.get();
    const auto expected_norm = ref_norm.get();
    const auto actual_norm = norm.get();
    require(std::memcmp(actual_sum.data(), expected_sum.data(), n*sizeof(float4)) == 0, "residual bytes");
    require(std::memcmp(actual_norm.data(), expected_norm.data(), n*sizeof(float4)) == 0, "normalized bytes");
    const auto expected_pack = ref_pack.get();
    const auto actual_pack = packed.get();
    for (size_t i = 0; i < actual_pack.size(); ++i) {
        if (actual_pack[i] != expected_pack[i]) {
            std::fprintf(stderr, "Kind=%d tokens=%d word=%zu was 0x%x, expected 0x%x\n",
                         Kind, tokens, i, unsigned(actual_pack[i]), unsigned(expected_pack[i]));
            std::exit(1);
        }
    }
}

} // namespace

int main() {
    for (int tokens : {2, 7, 8, 9, 15, 16}) {
        run<3>(tokens);
        run<4>(tokens);
        run<5>(tokens);
        run<7>(tokens);
    }
    std::puts("Muse cross-layer residual and packed query bytes match");
}
