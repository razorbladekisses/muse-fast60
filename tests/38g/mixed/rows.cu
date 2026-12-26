#include "muse-38g-mixed.cuh"

static thread_local bool muse_lc_reference = false;
template<int, int, int, ggml_type, ggml_type>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1(ggml_backend_cuda_context &, ggml_tensor *) {}

#include "muse-38g-mixed-attn.cuh"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define TEST_CUDA(call) do { const auto rc = (call); if (rc != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(rc)); return EXIT_FAILURE; } } while (0)
#define CHECK_EQUAL(actual, expected) do { if ((actual) != (expected)) { std::fprintf(stderr, "Check failed at line %d\n", __LINE__); return EXIT_FAILURE; } } while (0)

using namespace muse_38g_mixed;

int main() {
    constexpr int selected = 512;
    constexpr int page0 = 8;
    constexpr int page1 = 11;
    constexpr int first = page0 * page_rows + 37;
    constexpr int last = page1 * page_rows + 37;
    constexpr int modulo = first % page_rows;
    constexpr int copies = 2;

    half * hot[2] = {};
    int * tags[2] = {};
    float * original = nullptr;
    int64_t * row_ids = nullptr;
    int * pages = nullptr;
    half * output = nullptr;
    block_q4_0 * quantized = nullptr;
    std::array<view, copies> rings;
    TEST_CUDA(cudaSetDevice(0));

    for (int i = 0; i < copies; ++i) {
        TEST_CUDA(cudaMalloc(&hot[i], sizeof(half) * page_rows * columns));
        TEST_CUDA(cudaMalloc(&tags[i], sizeof(int) * page_rows));
        TEST_CUDA(cudaMemset(tags[i], -1, sizeof(int) * page_rows));
        rings[i] = view{hot[i], tags[i], page_rows};
    }
    TEST_CUDA(cudaMalloc(&original, sizeof(float) * copies * columns));
    TEST_CUDA(cudaMalloc(&row_ids, sizeof(int64_t) * copies));
    TEST_CUDA(cudaMalloc(&pages, sizeof(int) * copies));
    TEST_CUDA(cudaMalloc(&output, sizeof(half) * copies * selected * columns));
    TEST_CUDA(cudaMalloc(&quantized, sizeof(block_q4_0) * selected * (columns/QK4_0)));

    const std::array<int, copies> host_pages{page0,page1};
    const std::array<int64_t, copies> host_indices{first,last};
    std::array<float, copies * columns> source;
    for (int col = 0; col < columns; ++col) {
        source[col] = 1.125f + float(col) / 2048.0f;
        source[columns + col] = -2.5f + float(col) / 4096.0f;
    }
    std::vector<block_q4_0> q4(selected * (columns / QK4_0));
    for (auto & b : q4) {
        b.d = __float2half_rn(0.5f);
        std::memset(b.qs, 0xf1, sizeof(b.qs));
    }
    TEST_CUDA(cudaMemcpy(quantized, q4.data(), sizeof(block_q4_0) * q4.size(), cudaMemcpyHostToDevice));
    TEST_CUDA(cudaMemcpy(original, source.data(), sizeof(source), cudaMemcpyHostToDevice));
    TEST_CUDA(cudaMemcpy(row_ids, host_indices.data(), sizeof(host_indices), cudaMemcpyHostToDevice));
    TEST_CUDA(cudaMemcpy(pages, host_pages.data(), sizeof(host_pages), cudaMemcpyHostToDevice));

    // The last row in the batch wins a modulo alias. Both key and value
    // retain a value distinguishable from the Q4 encoding.
    store<<<2, columns>>>(rings[0], original, row_ids, columns, copies, max_context);
    store<<<2, columns>>>(rings[1], original, row_ids, columns, copies, max_context);
    materialize<<<selected, columns>>>(output, quantized, quantized, rings[0], rings[1], pages, selected, selected, columns);
    TEST_CUDA(cudaGetLastError());
    std::vector<half> host_output(copies * selected * columns);
    auto read = [&] {
        return cudaMemcpy(host_output.data(), output, sizeof(half) * host_output.size(), cudaMemcpyDeviceToHost);
    };
    TEST_CUDA(read());
    CHECK_EQUAL(__half2float(host_output[modulo*columns]), -3.5f);
    CHECK_EQUAL(__half2float(host_output[modulo*columns + 16]), 3.5f);
    CHECK_EQUAL(__half2float(host_output[(page_rows + modulo)*columns]), source[columns]);
    CHECK_EQUAL(__half2float(host_output[(selected + page_rows + modulo)*columns]), source[columns]);

    // Two groups see different physical positions. The group-1 hot values
    // come from its own half of each original source row.
    constexpr int group_width = columns / 2;
    materialize<<<dim3(selected, copies), group_width>>>(output, quantized, quantized,
        rings[0], rings[1], pages, page_rows, selected, group_width);
    TEST_CUDA(cudaGetLastError());
    TEST_CUDA(read());
    CHECK_EQUAL(__half2float(host_output[modulo*group_width]), -3.5f);
    CHECK_EQUAL(__half2float(host_output[(selected+modulo)*group_width]),
                __half2float(__float2half_rn(source[columns + group_width])));
    CHECK_EQUAL(__half2float(host_output[(selected+modulo+page_rows)*group_width]), -3.5f);
    CHECK_EQUAL(__half2float(host_output[(3*selected+modulo)*group_width]),
                __half2float(__float2half_rn(source[columns + group_width])));
    CHECK_EQUAL(__half2float(host_output[(3*selected+modulo+page_rows)*group_width]), -3.5f);

    // A rollback invalidates overlapping tags. One missing half of the
    // pair makes the attention read both K and V from the Q4 backing.
    invalidate_tags<<<2, 128>>>(rings[0], last, last + 1);
    materialize<<<selected, columns>>>(output, quantized, quantized, rings[0], rings[1], pages, selected, selected, columns);
    TEST_CUDA(cudaGetLastError());
    TEST_CUDA(read());
    CHECK_EQUAL(__half2float(host_output[(page_rows + modulo)*columns]), -3.5f);
    CHECK_EQUAL(__half2float(host_output[(selected + page_rows + modulo)*columns]), -3.5f);

    const std::array<int64_t, copies> duplicate{last, last};
    TEST_CUDA(cudaMemcpy(row_ids, duplicate.data(), sizeof(duplicate), cudaMemcpyHostToDevice));
    store<<<2, columns>>>(rings[1], original, row_ids, columns, copies, max_context);
    int tag;
    TEST_CUDA(cudaMemcpy(&tag, tags[1] + modulo, sizeof(tag), cudaMemcpyDeviceToHost));
    CHECK_EQUAL(tag, -1);

    for (int i = 0; i < copies; ++i) {
        TEST_CUDA(cudaFree(hot[i]));
        TEST_CUDA(cudaFree(tags[i]));
    }
    TEST_CUDA(cudaFree(original));
    TEST_CUDA(cudaFree(row_ids));
    TEST_CUDA(cudaFree(pages));
    TEST_CUDA(cudaFree(output));
    TEST_CUDA(cudaFree(quantized));
    std::puts("Mixed KV row precision, wrap collision, rollback, grouped and compensated layouts passed");
    return EXIT_SUCCESS;
}
