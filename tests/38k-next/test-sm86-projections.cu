#include "ggml-cuda/mmq.cuh"
#include "ggml-cuda/quantize.cuh"
#include "ggml-cuda/muse-38f-dense.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
using namespace muse_38f::dense;

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::abort();
    }
}

template<class T>
struct buffer {
    T * data = nullptr;
    explicit buffer(std::size_t count) { check(cudaMalloc(&data, count*sizeof(T))); }
    ~buffer() { check(cudaFree(data)); }
};

template<ggml_type T, int Panels>
void compare(int n) {
    using S = staging<T>;
    using block = typename S::block;
    constexpr int k = 6656;
    constexpr int m = 384;
    constexpr schedule sched{3,2};
    const int strips = n <= 16 ? 1 : n/(8*Panels);

    std::vector<block> weights(m*k/256*S::per_unit);
    auto * raw = reinterpret_cast<uint8_t *>(weights.data());
    for (std::size_t j = 0; j < weights.size()*sizeof(block); ++j) {
        raw[j] = uint8_t((17*j + j/19) ^ (51 + j/7));
    }
    for (std::size_t i = 0; i < weights.size(); ++i) {
        const half scale = __float2half_rn(0.00937f + float(i % 971)*0.00003914f);
        if constexpr (T == GGML_TYPE_Q2_K) {
            weights[i].dm = __halves2half2(scale, __float2half_rn(0.001732f));
        } else {
            weights[i].d = scale;
        }
    }
    std::vector<int4> act((k/256)*((n+7)/8)*MMQ_FEW_Q8_1_INT4);
    for (std::size_t i = 0; i < act.size(); ++i) {
        const int q = int((i*1781u) & 0x7f7f7f7fu);
        const float scale = 0.00083f + float(i % 1513)*0.00001785f;
        int meta;
        if constexpr (T == GGML_TYPE_IQ1_S || T == GGML_TYPE_Q2_K) {
            const auto h2 = __halves2half2(__float2half_rn(scale), __float2half_rn(1.307f*scale));
            std::memcpy(&meta, &h2, sizeof(meta));
        } else {
            std::memcpy(&meta, &scale, sizeof(meta));
        }
        act[i] = i % MMQ_FEW_Q8_1_INT4 < 128 ?
            make_int4(q, q ^ 0x10324167, q ^ 0x67321004, q ^ 0x02421117) :
            make_int4(meta, meta, meta, meta);
    }
    buffer<block> d_w(weights.size());
    buffer<int4> d_x(act.size());
    buffer<float> d_y(m*n);
    check(cudaMemcpy(d_w.data, weights.data(), weights.size()*sizeof(block), cudaMemcpyHostToDevice));
    check(cudaMemcpy(d_x.data, act.data(), act.size()*sizeof(int4), cudaMemcpyHostToDevice));
    const char * dw = reinterpret_cast<const char *>(d_w.data);
    std::vector<float> expected(m*n), actual(m*n);
    project<T, Panels><<<dim3(m/32, strips), dim3(32, 2)>>>(dw, d_x.data, d_y.data, k, m, n, sched);
    check(cudaGetLastError());
    check(cudaMemcpy(expected.data(), d_y.data, expected.size()*sizeof(float), cudaMemcpyDeviceToHost));
    bool nonzero = false;
    for (float value : expected) {
        if (!std::isfinite(value)) std::abort();
        nonzero = nonzero || value != 0.0f;
    }
    if (!nonzero) std::abort();

    const auto compare_result = [&](const char * variant) {
        check(cudaGetLastError());
        check(cudaMemcpy(actual.data(), d_y.data, actual.size()*sizeof(float), cudaMemcpyDeviceToHost));
        for (std::size_t i = 0; i < expected.size(); ++i) {
            if (std::memcmp(&expected[i], &actual[i], sizeof(float))) {
                std::fprintf(stderr, "SM86 matmul differs type=%d n=%d variant=%s index=%zu expected=%a got=%a\n",
                    int(T), n, variant, i, expected[i], actual[i]);
                std::abort();
            }
        }
        check(cudaMemset(d_y.data, 0xff, expected.size()*sizeof(float)));
    };
    check(cudaMemset(d_y.data, 0xff, expected.size()*sizeof(float)));
    project<T, Panels, false, 4><<<dim3(m/64, strips), dim3(32, 4)>>>(dw, d_x.data, d_y.data, k, m, n, sched);
    compare_result("four-warps");
    project<T, Panels, false, 2, true><<<dim3(m/32, strips), dim3(32, 2)>>>(dw, d_x.data, d_y.data, k, m, n, sched);
    compare_result("staged");

    std::vector<char> packed(weights.size()*sizeof(block));
    if (!muse38kn_weight::pack(muse38kn_weight::make(m, k/256, S::unit_size),
                              weights.data(), packed.data(), packed.size())) std::abort();
    buffer<char> device_packed(packed.size());
    check(cudaMemcpy(device_packed.data, packed.data(), packed.size(), cudaMemcpyHostToDevice));
    const char * native = device_packed.data;
    project<T, Panels, false, 4, false, true><<<dim3(m/64, strips), dim3(32, 4)>>>(
        native, d_x.data, d_y.data, k, m, n, sched);
    compare_result("packed-four-warps");
    project<T, Panels, false, 2, true, true><<<dim3(m/32, strips), dim3(32, 2)>>>(
        native, d_x.data, d_y.data, k, m, n, sched);
    compare_result("packed-staged");

    if constexpr (T == GGML_TYPE_IQ2_XS || T == GGML_TYPE_IQ2_XXS) {
        project<T, Panels, false, 4, false, false, true><<<dim3(m/64, strips), dim3(32, 4)>>>(
            dw, d_x.data, d_y.data, k, m, n, sched);
        compare_result("vector-four-warps");
        project<T, Panels, false, 2, true, true, true><<<dim3(m/32, strips), dim3(32, 2)>>>(
            native, d_x.data, d_y.data, k, m, n, sched);
        compare_result("vector-packed-staged");
    }
}

template<ggml_type T>
void compare_format() {
    compare<T,1>(7);
    compare<T,2>(15);
    compare<T,4>(64);
}
} // namespace

int main() {
    int dev = 0;
    cudaDeviceProp info{};
    check(cudaGetDevice(&dev));
    check(cudaGetDeviceProperties(&info, dev));
    if (info.major != 8 || info.minor != 6) {
        std::fprintf(stderr, "SM86 comparison needs a compute capability 8.6 device\n");
        return 1;
    }
    compare_format<GGML_TYPE_IQ1_S>();
    compare_format<GGML_TYPE_IQ2_XS>();
    compare_format<GGML_TYPE_IQ2_XXS>();
    compare_format<GGML_TYPE_Q2_0>();
    compare_format<GGML_TYPE_Q2_K>();
    compare_format<GGML_TYPE_Q3_K>();
    compare_format<GGML_TYPE_IQ4_XS>();
    std::puts("38k-next SM86 projection variants and combined packed layouts match bit for bit");
}
