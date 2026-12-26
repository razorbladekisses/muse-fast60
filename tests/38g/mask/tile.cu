#include "fattn-mma-f16.cuh"

#include <array>
#include <cstdio>

static __global__ void mask_fixture(const uint32_t * bits, const int32_t * map, half * out, uint3 magic,
                                   int tile_start, int columns, int first_query) {
    __shared__ half tile[8*(64 + 8)];
    flash_attn_ext_f16_load_mask<8, 4, 64, false, false, false>(
        nullptr, tile, 0, tile_start, columns, first_query, magic, map, bits);
    __syncthreads();
    for (int i = int(threadIdx.y)*32 + int(threadIdx.x); i < 8*64; i += 4*32) {
        out[i] = tile[i/64*(64 + 8) + i%64];
    }
}

#define OK(call) do { if ((call) != cudaSuccess) return 1; } while (false)

int main() {
    std::array<uint32_t, 128> bits{};
    std::array<int32_t, 128> map{};
    for (int i = 0; i < 128; ++i) {
        bits[i] = 1664525u*uint32_t(i) + 1013904223u;
        map[i] = (i*73) % 128;
    }
    uint32_t * gpu_bits = nullptr;
    int32_t * gpu_map = nullptr;
    half * gpu_output = nullptr;
    std::array<half, 8*64> output{};
    OK(cudaMalloc(&gpu_bits, sizeof bits));
    OK(cudaMalloc(&gpu_map, sizeof map));
    OK(cudaMalloc(&gpu_output, sizeof output));
    OK(cudaMemcpy(gpu_bits, bits.data(), sizeof bits, cudaMemcpyHostToDevice));
    OK(cudaMemcpy(gpu_map, map.data(), sizeof map, cudaMemcpyHostToDevice));
    for (const int width : {8, 16, 24, 32}) {
        for (const bool remap : {false, true}) {
            for (const int columns : {37, 64}) {
                for (const int first_query : {0, 4, width - 3}) {
                    mask_fixture<<<1, dim3(32, 4)>>>(gpu_bits, remap ? gpu_map : nullptr, gpu_output,
                                                     init_fastdiv_values(width), 64, columns, first_query);
                    OK(cudaGetLastError());
                    OK(cudaMemcpy(output.data(), gpu_output, sizeof output, cudaMemcpyDeviceToHost));
                    for (int i = 0; i < int(output.size()); ++i) {
                        const int query = (first_query + i/64) % width;
                        const int col = i % 64;
                        const int key = remap ? map[64 + col] : 64 + col;
                        const bool visible = col < columns && (bits[key] & (uint32_t(1) << query));
                        const float expected = visible ? 0.0f : -INFINITY;
                        if (__half2float(output[i]) != expected) return 2;
                    }
                }
            }
        }
    }
    OK(cudaFree(gpu_bits));
    OK(cudaFree(gpu_map));
    OK(cudaFree(gpu_output));
    std::puts("CUDA visibility tiles passed for 8, 16, 24 and 32 rows");
}
