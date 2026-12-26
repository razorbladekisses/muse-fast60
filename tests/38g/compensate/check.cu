#include "muse-38g-compensate-kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(expr) do { \
    if (!(expr)) { \
        std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr); \
        std::exit(1); \
    } \
} while (0)

template<typename T>
struct allocation {
    T * data = nullptr;

    explicit allocation(size_t count) {
        CHECK(cudaMalloc(&data, count*sizeof(T)) == cudaSuccess);
    }

    ~allocation() {
        CHECK(cudaFree(data) == cudaSuccess);
    }

    void upload(const std::vector<T> & value) {
        CHECK(cudaMemcpy(data, value.data(), value.size()*sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess);
    }

    void download(std::vector<T> & value) {
        CHECK(cudaMemcpy(value.data(), data, value.size()*sizeof(T), cudaMemcpyDeviceToHost) == cudaSuccess);
    }
};

static void check_shape(int pages, int queries, bool summarize) {
    using namespace muse_compensate;
    const int rows = pages*page_rows;
    const int mask_stride = rows + 8;
    const int pages_per_stratum = (pages + strata - 1)/strata;
    const int selected_count = 5;

    std::vector<int> chosen{0, 2, 3, pages/2, pages - 1};
    std::vector<stratum> plan(strata);
    std::vector<half> mask(size_t(mask_stride)*queries, __float2half(0));
    // A gap common to all queries and two branch-dependent positions.
    for (int q = 0; q < queries; ++q) mask[size_t(q)*mask_stride + 270] = __float2half(-INFINITY);
    mask[280] = __float2half(-INFINITY);
    mask[size_t(queries - 1)*mask_stride + 285] = __float2half(-2.0f);

    allocation<int> chosen_dev(selected_count);
    allocation<half> mask_dev(mask.size());
    allocation<stratum> plan_dev(strata);
    chosen_dev.upload(chosen);
    mask_dev.upload(mask);
    plan_strata<<<strata, threads>>>(mask_dev.data, mask_stride, queries, pages,
        chosen_dev.data, selected_count, plan_dev.data);
    plan_dev.download(plan);
    for (int j = 0; j < strata; ++j) {
        std::vector<int> eligible;
        // Sampling order matches the coalesced CUDA mask traversal.
        for (int lane = 0; lane < threads; ++lane) {
            for (int i = 0; i < pages_per_stratum; ++i) {
                const int page = j*pages_per_stratum + i;
                if (page >= pages || std::binary_search(chosen.begin(), chosen.end(), page)) continue;
                const int position = page*page_rows + lane;
                bool visible = true;
                for (int q = 0; q < queries; ++q) {
                    visible &= __half2float(mask[size_t(q)*mask_stride + position]) == 0.0f;
                }
                if (visible) eligible.push_back(position);
            }
        }
        CHECK(plan[j].count == int(eligible.size()));
        const int s = std::min(plan[j].count, samples);
        for (int i = 0; i < s; ++i) {
            CHECK(plan[j].row[i] == eligible[(2*i + 1)*eligible.size()/(2*s)]);
        }
    }
    if (!summarize) return;

    constexpr int blocks_per_row = 2*dim/QK4_0;
    std::vector<block_q4_0> k(size_t(rows)*blocks_per_row);
    std::vector<block_q4_0> v(k.size());
    for (int row = 0; row < rows; ++row) {
        const bool excluded = std::binary_search(chosen.begin(), chosen.end(), row/page_rows) ||
            row == 270 || row == 280 || row == 285;
        for (int b = 0; b < blocks_per_row; ++b) {
            auto & kb = k[row*blocks_per_row + b];
            auto & vb = v[row*blocks_per_row + b];
            kb.d = vb.d = __float2half(0.5f);
            std::fill_n(kb.qs, 16, excluded ? 0xff : 0x8f);
            std::fill_n(vb.qs, 16, excluded ? 0xff : 0xf8);
        }
    }
    std::vector<block_q4_0> result_k(strata*blocks_per_row);
    std::vector<block_q4_0> result_v(result_k.size());
    std::vector<half> result_mask(queries*(strata + 16), __float2half(-123));
    allocation<block_q4_0> k_dev(k.size()), v_dev(v.size());
    allocation<block_q4_0> sk_dev(result_k.size()), sv_dev(result_v.size());
    allocation<half> bias_dev(result_mask.size());
    k_dev.upload(k);
    v_dev.upload(v);
    bias_dev.upload(result_mask);

    summarize_q4<<<dim3(strata, 2), threads>>>(k_dev.data, v_dev.data, blocks_per_row,
        sk_dev.data, sv_dev.data, blocks_per_row, 2, strata, plan_dev.data, bias_dev.data + 16,
        strata + 16, queries, queries, 1.0f);
    sk_dev.download(result_k);
    sv_dev.download(result_v);
    bias_dev.download(result_mask);

    double normalizer = 17.0*std::exp(2.0);
    double expected_normalizer = normalizer;
    double numerator = -normalizer;
    double expected_numerator = numerator;
    for (int j = 0; j < strata; ++j) {
        for (int q = 0; q < queries; ++q) {
            for (int pad = 0; pad < 16; ++pad) {
                CHECK(__half2float(result_mask[q*(strata + 16) + pad]) == -123.0f);
            }
            const float bias = __half2float(result_mask[q*(strata + 16) + 16 + j]);
            if (plan[j].count) CHECK(std::abs(bias - std::log(float(plan[j].count))) < 0.003f);
            else CHECK(std::isinf(bias) && bias < 0.0f);
        }
        if (!plan[j].count) continue;
        for (int b = 0; b < blocks_per_row; ++b) {
            const auto & a = result_k[j*blocks_per_row + b];
            const auto & w = result_v[j*blocks_per_row + b];
            CHECK(__half2float(a.d) == 0.5f && __half2float(w.d) == 0.5f);
            for (int i = 0; i < 16; ++i) CHECK(a.qs[i] == 0x8f && w.qs[i] == 0xf8);
        }
        const double weight = std::exp(3.5 + __half2float(result_mask[16 + j]));
        normalizer += weight;
        numerator += 3.5*weight;
        expected_normalizer += std::exp(3.5)*plan[j].count;
        expected_numerator += 3.5*std::exp(3.5)*plan[j].count;
    }
    CHECK(std::abs(normalizer/expected_normalizer - 1.0) < 0.003);
    CHECK(std::abs(numerator/normalizer - expected_numerator/expected_normalizer) < 0.003);
}

static void check_groups() {
    using namespace muse_compensate;
    constexpr int pages = 6;
    constexpr int queries = 3;
    constexpr int padded = 8;
    constexpr int blocks_per_head = dim/QK4_0;
    std::vector<int> chosen{0, 1, -1, 1, 2, 3};
    std::vector<half> mask(queries*pages*page_rows, __float2half(0));
    std::vector<stratum> plan(2*strata);
    std::vector<block_q4_0> kv(pages*page_rows*2*blocks_per_head);
    for (int i = 0; i < int(kv.size()); ++i) {
        kv[i].d = __float2half(0.5f*(1 + (i/blocks_per_head)%2));
        std::fill_n(kv[i].qs, 16, 0xf8);
    }
    allocation<int> chosen_dev(chosen.size());
    allocation<half> mask_dev(mask.size());
    allocation<stratum> plan_dev(plan.size());
    allocation<block_q4_0> kv_dev(kv.size());
    std::vector<block_q4_0> summary(2*strata*blocks_per_head);
    std::vector<half> bias(2*padded*strata);
    allocation<block_q4_0> k_out(summary.size()), v_out(summary.size());
    allocation<half> bias_dev(bias.size());
    chosen_dev.upload(chosen);
    mask_dev.upload(mask);
    kv_dev.upload(kv);
    plan_strata<<<dim3(strata, 2), threads>>>(mask_dev.data, pages*page_rows, queries, pages,
        chosen_dev.data, 3, plan_dev.data);
    summarize_q4<<<dim3(strata, 2, 2), threads>>>(kv_dev.data, kv_dev.data, 2*blocks_per_head,
        k_out.data, v_out.data, blocks_per_head, 1, strata, plan_dev.data, bias_dev.data,
        strata, queries, padded, 1.0f);
    plan_dev.download(plan);
    k_out.download(summary);
    bias_dev.download(bias);
    CHECK(plan[0].count == 0 && plan[1].count == 0 && plan[2].count == page_rows);
    CHECK(plan[strata].count == page_rows && plan[strata + 1].count == 0 && plan[strata + 2].count == 0);
    CHECK(__half2float(summary[2*blocks_per_head].d) == 0.5f);
    CHECK(__half2float(summary[strata*blocks_per_head].d) == 1.0f);
    CHECK(std::isfinite(__half2float(bias[padded*strata])));
    CHECK(std::isinf(__half2float(bias[(padded + queries)*strata])));
}

int main() {
    check_shape(259, 3, true);
    check_shape(4096, 16, false);
    check_groups();
    std::puts("Compensation visibility, Q4 summaries and softmax weight passed");
}
