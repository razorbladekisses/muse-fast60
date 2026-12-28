#include "muse-38f.cuh"
#include "xx-pack.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
constexpr uint32_t canary = 0x7fc55555u;

void check(cudaError_t err, const char * operation) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(err));
        std::exit(1);
    }
}

template<typename T>
struct buffer {
    explicit buffer(std::size_t count) : count(count) {
        check(cudaMalloc(&ptr, count * sizeof(T)), "allocate");
    }
    buffer(const buffer &) = delete;
    buffer & operator=(const buffer &) = delete;
    ~buffer() { cudaFree(ptr); }

    void upload(const std::vector<T> & host) {
        if (host.size() != count) std::abort();
        check(cudaMemcpy(ptr, host.data(), count * sizeof(T), cudaMemcpyHostToDevice), "upload");
    }

    T * ptr = nullptr;
    const std::size_t count;
};

uint32_t random(uint32_t & state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

std::vector<uint32_t> weights(int k, int m, uint32_t seed) {
    std::vector<muse_iq::IXX> blocks(std::size_t(m) * (k / 256));
    for (auto & block : blocks) {
        block.d = 0x2000 | (random(seed) & 0x0fffu);
        for (auto & b : block.lo) b = uint8_t(random(seed));
        for (auto & b : block.meta) b = uint8_t(random(seed));
    }
    std::vector<uint32_t> packed(muse38kn::iq3::tile_words * blocks.size() / 16);
    muse_iq::packxx(blocks.data(), packed.data(), k, m);
    return packed;
}

std::vector<float> activations(int k, int n, int stride) {
    uint32_t seed = 0x83572456u;
    std::vector<float> result(std::size_t(stride) * n, 9.0f);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < k; ++i) {
            const int value = int(random(seed) & 0xffffu) - 32768;
            result[j * stride + i] = (i / 32 + j) % 7 ? float(value) / 4096.0f : 0.0f;
        }
    }
    return result;
}

void compare(const buffer<uint32_t> & actual, const buffer<uint32_t> & parent,
             int m, int n, int stride) {
    if (actual.count != parent.count) std::abort();
    check(cudaGetLastError(), "launch");
    std::vector<uint32_t> a(actual.count), b(parent.count);
    check(cudaMemcpy(a.data(), actual.ptr, a.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost), "read result");
    check(cudaMemcpy(b.data(), parent.ptr, b.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost), "read parent");
    for (std::size_t i = 0; i < a.size(); ++i) {
        const bool output = i / stride < std::size_t(n) && i % stride < std::size_t(m);
        if (output ? (a[i] != b[i] || (b[i] & 0x7f800000u) == 0x7f800000u)
                   : (a[i] != canary || b[i] != canary)) {
            std::fprintf(stderr, "difference at M=%d width=%d row=%zu column=%zu: %08x != %08x\n",
                         m, n, i % stride, i / stride, a[i], b[i]);
            std::exit(2);
        }
    }
}

template<int Panels, int Warps>
void test_projection(int k, int m, int n, bool single_token) {
    const int is = k + 16;
    const int os = m + 4;
    const auto packed_w = weights(k, m, 0x23abad51u);
    buffer<uint32_t> w(packed_w.size());
    w.upload(packed_w);
    buffer<float> x(16 * is);
    x.upload(activations(k, 16, is));
    buffer<uint32_t> packed(Panels * 576 * (k / 256));
    if (n == 1) {
        muse_iq::act<float, false, true><<<dim3(8, k / 256), 64>>>(
            x.ptr, packed.ptr, k, n, is);
    } else {
        muse_38f::pack(x.ptr, nullptr, packed.ptr, nullptr, k, n, is, true, false, nullptr);
    }
    check(cudaGetLastError(), "activation packing");

    buffer<uint32_t> actual(17 * os), parent(17 * os);
    const std::vector<uint32_t> fill(actual.count, canary);
    actual.upload(fill);
    parent.upload(fill);
    auto * a = reinterpret_cast<float *>(actual.ptr);
    auto * b = reinterpret_cast<float *>(parent.ptr);
    if (single_token) {
        if constexpr (Panels == 1) {
            muse38kn::iq3::project<Warps, Panels, true><<<m / 16, 32 * Warps>>>(
                w.ptr, packed.ptr, a, k, n, os);
            muse_iq::ixx<Warps, 1, 0, true, 4><<<m / 16, 32 * Warps>>>(
                w.ptr, packed.ptr, b, k, n, os);
        } else {
            std::abort();
        }
    } else {
        muse38kn::iq3::project<Warps, Panels><<<m / 16, 32 * Warps>>>(w.ptr, packed.ptr, a, k, n, os);
        muse_38f::projection<7, Warps, Panels><<<m / 16, 32 * Warps>>>(w.ptr, packed.ptr, b, k, n, os);
    }
    compare(actual, parent, m, n, os);

    if (n == 9 && k == 6656) {
        cudaStream_t stream;
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream");
        actual.upload(fill);
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
        muse38kn::iq3::project<Warps, Panels><<<m / 16, 32 * Warps, 0, stream>>>(
            w.ptr, packed.ptr, a, k, n, os);
        cudaGraph_t graph;
        check(cudaStreamEndCapture(stream, &graph), "end capture");
        cudaGraphExec_t exec;
        check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate capture");
        check(cudaGraphLaunch(exec, stream), "replay capture");
        check(cudaStreamSynchronize(stream), "complete capture");
        compare(actual, parent, m, n, os);
        check(cudaGraphExecDestroy(exec), "destroy execution");
        check(cudaGraphDestroy(graph), "destroy graph");
        check(cudaStreamDestroy(stream), "destroy stream");
    }
}

void test_pair(int n) {
    constexpr int k = 6656, m = 19968, stride = k;
    const auto w0 = weights(k, m, 0xc2ee9161u);
    const auto w1 = weights(k, m, 0x17a1d645u);
    buffer<uint32_t> l(w0.size()), r(w1.size());
    l.upload(w0);
    r.upload(w1);
    buffer<float> x(16 * stride);
    x.upload(activations(k, 16, stride));
    buffer<uint32_t> packed(((n + 7) / 8) * 576 * (k / 256));
    muse_38f::pack(x.ptr, nullptr, packed.ptr, nullptr, k, n, stride, true, false, nullptr);

    buffer<uint32_t> a0((n + 1) * m), a1(a0.count), b0(a0.count), b1(a0.count);
    const std::vector<uint32_t> fill(a0.count, canary);
    for (auto * out : {&a0, &a1, &b0, &b1}) out->upload(fill);
    muse_38f::pair(7, 7, l.ptr, r.ptr, packed.ptr, packed.ptr, reinterpret_cast<float *>(a0.ptr),
                  reinterpret_cast<float *>(a1.ptr), n, nullptr, true);
    muse_38f::pair(7, 7, l.ptr, r.ptr, packed.ptr, packed.ptr, reinterpret_cast<float *>(b0.ptr),
                  reinterpret_cast<float *>(b1.ptr), n, nullptr, false);
    compare(a0, b0, m, n, m);
    compare(a1, b1, m, n, m);
}
} // namespace

int main() {
    int dev;
    check(cudaGetDevice(&dev), "current device");
    cudaDeviceProp prop;
    check(cudaGetDeviceProperties(&prop, dev), "device properties");
    if (prop.major != 8 || prop.minor != 6) {
        std::fprintf(stderr, "This fixture requires SM86\n");
        return 3;
    }
    test_projection<1, 4>(4096, 64, 1, true);
    test_projection<1, 2>(6656, 64, 2, false);
    test_projection<1, 4>(19968, 64, 7, false);
    test_projection<1, 4>(6656, 64, 8, false);
    test_projection<2, 4>(6656, 64, 9, false);
    test_projection<2, 2>(6656, 64, 15, false);
    test_projection<2, 4>(4096, 64, 16, false);
    test_pair(8);
    test_pair(16);
    std::puts("IQ3_XXS SM86 projection and paired projection match 38k bit for bit");
}
