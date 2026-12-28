#include "ggml-cuda/muse-38kn-ffn.cuh"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::abort();
    }
}

template<class T> struct buffer {
    T * data = nullptr;
    size_t count;
    explicit buffer(size_t n) : count(n) { check(cudaMalloc(&data, n*sizeof(T))); }
    explicit buffer(const std::vector<T> & src) : buffer(src.size()) {
        check(cudaMemcpy(data, src.data(), count*sizeof(T), cudaMemcpyHostToDevice));
    }
    ~buffer() { check(cudaFree(data)); }
    std::vector<T> read() const {
        std::vector<T> dst(count);
        check(cudaMemcpy(dst.data(), data, count*sizeof(T), cudaMemcpyDeviceToHost));
        return dst;
    }
};

constexpr int input_width = 5*256;
constexpr int output_rows = 64;

std::vector<uint32_t> packed_weights(int kind, int seed) {
    std::mt19937 generator(seed);
    const int words = kind == 5 ? 328 : kind == 7 ? 392 : 440;
    std::vector<uint32_t> data(words*(input_width/256)*(output_rows/16));
    for (size_t i = 0; i < data.size(); ++i) {
        // The first eight words in each group carry FP16 scales.
        const auto raw = generator();
        data[i] = i % words < 8 ? 0x20002000u + (raw & 0x00550055u) : raw;
    }
    return data;
}

template<int Panels>
void reference_projection(int kind, const uint32_t * w, const uint32_t * x, float * y, int tokens) {
    constexpr int tiles = output_rows/16;
    if (kind == 5) {
        constexpr int warps = Panels == 2 ? 1 : 2;
        muse_38f::projection<5, warps, Panels><<<tiles, 32*warps>>>(
            w, x, y, input_width, tokens, output_rows);
    } else if (kind == 7) {
        muse_38f::projection<7, 2, Panels><<<tiles, 64>>>(
            w, x, y, input_width, tokens, output_rows);
    } else {
        muse_38f::projection<3, 2, Panels><<<tiles, 64>>>(
            w, x, y, input_width, tokens, output_rows);
    }
    check(cudaGetLastError());
}

__global__ void unfused_glu(const float * gate, const float * up, float * output, int count) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < count) {
        output[i] = up[i] * ggml_cuda_op_silu_single(gate[i]);
    }
}

void compare_fused_pair(int gate_kind, int up_kind, int tokens) {
    const bool dual = (gate_kind == 7) != (up_kind == 7);
    const int act_words = (tokens+7)/8 * (input_width/256) * 576;
    std::vector<float> x(input_width*tokens);
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = (int((i*37 + i/29) % 151) - 75)/96.0f;
    }
    buffer<uint32_t> gate(packed_weights(gate_kind, 17)), up(packed_weights(up_kind, 41));
    buffer<uint32_t> activation(act_words*(1 + dual));
    buffer<float> input(x);
    const int count = tokens*output_rows;
    buffer<float> gate_values(count), up_values(count), ref(count), result(count);
    auto * alternate = dual ? activation.data + act_words : nullptr;
    muse_38f::pack(input.data, nullptr, activation.data, alternate, input_width, tokens,
                   input_width, gate_kind == 7 && up_kind == 7, false, nullptr);
    check(cudaGetLastError());
    const auto * a = dual && gate_kind == 7 ? alternate : activation.data;
    const auto * b = dual && up_kind == 7 ? alternate : activation.data;
    if (tokens > 8) {
        reference_projection<2>(gate_kind, gate.data, a, gate_values.data, tokens);
        reference_projection<2>(up_kind, up.data, b, up_values.data, tokens);
    } else {
        reference_projection<1>(gate_kind, gate.data, a, gate_values.data, tokens);
        reference_projection<1>(up_kind, up.data, b, up_values.data, tokens);
    }
    unfused_glu<<<(count+127)/128,128>>>(gate_values.data, up_values.data, ref.data, count);
    check(cudaGetLastError());
    const auto expected = ref.read();
    const auto compare = [&](bool async_xx) {
        muse38kn::ffn::launch_swiglu(gate_kind, up_kind, gate.data, up.data, a, b, result.data,
                                    input_width, tokens, output_rows, nullptr, async_xx);
        check(cudaGetLastError());
        const auto actual = result.read();
        assert(std::all_of(actual.begin(), actual.end(), [](float f) { return std::isfinite(f); }));
        assert(std::memcmp(expected.data(), actual.data(), count*sizeof(float)) == 0);
    };
    compare(false);
    if (gate_kind == 7 || up_kind == 7) {
        compare(true);
    }
}

__global__ void unfused_sigmoid(const float * gate, const float * value, float * product, int count) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < count) {
        product[i] = 1.0f/(1.0f + expf(-gate[i]));
        product[i] *= value[i];
    }
}

template<bool XX, bool Aff, bool Rotate = false>
void compare_sigmoid_pack(int tokens) {
    constexpr int width = 512;
    const int stride = (tokens+63)/64*64;
    const int count = tokens*width;
    std::vector<float> gate(count), value(count);
    for (int i = 0; i < count; ++i) {
        gate[i] = ((i*73 + i/29) % 223 - 111)*0.125f;
        value[i] = ((i*53 + i/47) % 113 - 56)*0.03125f;
    }
    buffer<float> a(gate), b(value), product(count);
    buffer<uint32_t> actual(stride/8*(width/256)*576), expected(actual.count);
    unfused_sigmoid<<<(count+127)/128,128>>>(a.data, b.data, product.data, count);
    check(cudaGetLastError());
    const dim3 grid(stride, width/256);
    muse_iq::act64<float,XX,Aff,false,Rotate><<<grid,64>>>(
            product.data, expected.data, width, tokens, width);
    check(cudaGetLastError());
    muse_iq::act64<float,XX,Aff,true,Rotate,true><<<grid,64>>>(
            a.data, actual.data, width, tokens, width, b.data);
    check(cudaGetLastError());
    assert(actual.read() == expected.read());
}

} // namespace

int main() {
    using muse38kn::ffn::matching_packed_pair;
    static_assert(!matching_packed_pair(4, 7, 8));
    static_assert(!matching_packed_pair(7, 5, 16));
    static_assert(!matching_packed_pair(7, 3, 1));
    static_assert(!matching_packed_pair(5, 5, 32));
    int cases = 0;
    for (int n : {2,7,8,9,15,16}) {
        for (int a : {3,5,7}) {
            for (int b : {3,5,7}) {
                if (!matching_packed_pair(a, b, n)) {
                    continue;
                }
                compare_fused_pair(a, b, n);
                ++cases;
            }
        }
    }
    for (int n : {64,127,256,512}) {
        compare_sigmoid_pack<false,false>(n);
        compare_sigmoid_pack<true,false>(n);
        compare_sigmoid_pack<false,true>(n);
        compare_sigmoid_pack<false,false,true>(n);
        compare_sigmoid_pack<true,false,true>(n);
    }
    std::printf("38k-next CUDA fusion fixture passed %d paired SwiGLU cases and 20 sigmoid packs\n", cases);
}
