#include "muse-next/verify/head.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

using namespace muse_verify;

static void check(cudaError_t status) {
    if (status == cudaSuccess) return;
    std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
    std::exit(1);
}

template<typename T>
struct device_data {
    T * ptr;
    explicit device_data(size_t count) {
        check(cudaMalloc(&ptr, count*sizeof(T)));
    }
    ~device_data() { check(cudaFree(ptr)); }
    void set(const std::vector<T> & host) {
        check(cudaMemcpy(ptr, host.data(), host.size()*sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> get(size_t count) const {
        std::vector<T> out(count);
        check(cudaMemcpy(out.data(), ptr, count*sizeof(T), cudaMemcpyDeviceToHost));
        return out;
    }
};

template<int Panels>
static __global__ void emit_epilogue(const float * source, float * output, int cols,
        head_transform transform, winner * tiles) {
    const int lane = threadIdx.x;
    const int tile = blockIdx.x;
    head_epilogue<Panels> out{transform, tiles, tile, cols};
    #pragma unroll
    for (int g = 0; g < Panels; ++g) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int col = g*8 + 2*(lane%4) + i%2;
            const int row = tile*head_tile_vocab + lane/4 + 8*(i/2);
            if (col < cols) out(output, col, vocabulary, row, source[col*vocabulary + row]);
        }
    }
    out.finish();
}

static __global__ void separate_scale(const float * raw, float * out, size_t size, float s, float b) {
    const size_t i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < size) out[i] = s*raw[i] + b;
}

static __global__ void separate_softcap(const float * raw, float * out, size_t size, float scale, float cap) {
    const size_t i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < size) out[i] = tanhf(scale*raw[i])*cap;
}

template<int Panels>
static void run(int cols, head_transform transform) {
    const size_t count = size_t(vocabulary)*cols;
    const size_t nparts = size_t(partitions)*cols;
    std::vector<float> input(count);
    for (size_t i = 0; i < count; ++i) {
        input[i] = float(int((i*15791 + i/499) % 2048) - 1536)*0.015625f;
    }
    // Place equal maxima across tiles and partitions. With softcap, large
    // distinct values also become equal, so reduction must follow the cap.
    input[65535] = 10240.f;
    input[131072] = 20000.f;
    input[vocabulary + 8191] = 192.f;
    input[vocabulary + 8192] = 192.f;
    input[2*vocabulary + 17] = -std::numeric_limits<float>::infinity();
    input[3*vocabulary + 202047] = std::numeric_limits<float>::infinity();
    input[4*vocabulary + 11098] = std::numeric_limits<float>::quiet_NaN();
    for (int j = 0; j < head_tile_vocab; ++j) {
        input[5*vocabulary + j] = -std::numeric_limits<float>::infinity();
    }

    device_data<float> raw(count), fused_logits(count), ref_logits(count);
    device_data<winner> tiles(size_t(head_tiles)*cols), fused_parts(nparts), ref_parts(nparts);
    raw.set(input);
    emit_epilogue<Panels><<<head_tiles, 32>>>(raw.ptr, fused_logits.ptr, cols, transform, tiles.ptr);
    const int grid = int((count + 255)/256);
    separate_scale<<<grid, 256>>>(raw.ptr, ref_logits.ptr, count, transform.scale, transform.bias);
    if (transform.cap > 0.f) {
        separate_softcap<<<grid, 256>>>(ref_logits.ptr, ref_logits.ptr, count, transform.inverse_cap, transform.cap);
    }
    merge_head_tiles<<<dim3(partitions, cols), threads>>>(tiles.ptr, cols, fused_parts.ptr);
    reduce_logits<true><<<dim3(partitions, cols), threads>>>(ref_logits.ptr, vocabulary, ref_parts.ptr);
    check(cudaGetLastError());

    const auto fused = fused_logits.get(count);
    const auto reference = ref_logits.get(count);
    for (size_t i = 0; i < count; ++i) {
        if (std::memcmp(&fused[i], &reference[i], sizeof(float)) && !(std::isnan(fused[i]) && std::isnan(reference[i]))) {
            std::fprintf(stderr, "output differs at %zu: %.9g != %.9g\n", i, fused[i], reference[i]);
            std::exit(1);
        }
    }

    const auto pa = fused_parts.get(nparts);
    const auto pb = ref_parts.get(nparts);
    for (size_t i = 0; i < nparts; ++i) {
        if (pa[i].id != pb[i].id || pa[i].logit != pb[i].logit || pa[i].ties != pb[i].ties ||
                pa[i].invalid != pb[i].invalid) {
            std::fprintf(stderr, "greedy partition differs at %zu\n", i);
            std::exit(1);
        }
    }

    device_data<muse_recycle::top_row> temp(nparts), alt1(cols), alt2(cols);
    const cudaStream_t stream = nullptr;
    check(recycle_head(fused_logits.ptr, vocabulary, tiles.ptr, cols, temp.ptr, alt1.ptr, stream));
    check(muse_recycle::launch(ref_logits.ptr, vocabulary, cols, temp.ptr, alt2.ptr, stream));
    const auto ra = alt1.get(cols);
    const auto rb = alt2.get(cols);
    for (int i = 0; i < cols; ++i) {
        if (ra[i].count != rb[i].count) {
            std::fprintf(stderr, "recycled candidate count differs for row %d\n", i);
            std::exit(1);
        }
        for (int j = 0; j < ra[i].count; ++j) {
            if (ra[i].data[j].id != rb[i].data[j].id || ra[i].data[j].logit != rb[i].data[j].logit) {
                std::fprintf(stderr, "recycled candidate differs at row %d rank %d\n", i, j);
                std::exit(1);
            }
        }
    }
}

int main() {
    run<1>(7, {0.196116f, 0.f});
    run<1>(8, {0.196116f, 0.f, 0.05f, 20.f});
    run<2>(9, {0.196116f, 0.125f});
    run<2>(16, {0.196116f, 0.f, 0.05f, 20.f});
    std::puts("38k-next output epilogue, greedy partitions, and recycled candidates match");
}
