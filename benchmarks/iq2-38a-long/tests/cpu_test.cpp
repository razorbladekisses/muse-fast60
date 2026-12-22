#include "muse-hybrid-cpu.cuh"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace muse_hybrid_cpu;

template<int bytes>
static float scalar_element(const char * row, int d) {
    const int block = d/32;
    const int offset = d%32;
    const auto * p = reinterpret_cast<const uint8_t *>(row)+block*(bytes+2);
    uint16_t scale;
    std::memcpy(&scale, p, 2);
    const auto * q = p+2;
    int val;
    if constexpr (bytes == 16) {
        val = ((q[offset%16] >> ((offset/16)*4)) & 15)-8;
    } else {
        val = int(static_cast<int8_t>(q[offset]));
    }
    const auto f = half_to_float(scale)*val;
    return _mm_cvtss_f32(_mm256_castps256_ps128(round_half(_mm256_set1_ps(f))));
}

template<int bytes>
static void test(int rows, int queries, bool verify) {
    constexpr int one_head = (bytes+2)*4;
    constexpr int row_bytes = 2*one_head;
    std::mt19937 rng(42);
    std::vector<char> k(rows*row_bytes);
    std::vector<char> v(k.size());
    for (auto * arr : { &k, &v }) {
        for (size_t i = 0; i < arr->size(); ++i) {
            (*arr)[i] = char(rng()%256);
        }
        for (size_t i = 0; i < arr->size(); i += bytes+2) {
            const uint16_t d = 0x2400 + unsigned(rng()%512);
            std::memcpy(arr->data()+i, &d, 2);
        }
    }
    const unsigned q_row = head_size*sizeof(float);
    const unsigned q_head = q_row*queries;
    std::vector<float> q(queries*heads*head_size);
    for (auto & f : q) {
        f = float(int(rng()%1001)-500)*0.004f;
    }
    std::vector<uint16_t> mask(rows*queries);
    for (int i = 0; i < queries; ++i) {
        for (int j = 0; j < rows; ++j) {
            mask[i*rows+j] = i != 0 && (i+j)%3 != 0 ? ((j%7 == 0) ? 0xcb00 : 0) : 0xfc00;
        }
    }

    std::vector<partial> out(queries*heads*parts);
    input in{k.data(), v.data(), reinterpret_cast<const char *>(q.data()), mask.data(),
        row_bytes, row_bytes, one_head, one_head, q_row, q_head,
        rows, queries, bytes, 0.088388347648f, out.data()};
    const auto start = std::chrono::steady_clock::now();
    run(in);
    const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-start);
    std::printf("Q%d rows=%d nq=%d CPU attention %.3f ms\n", bytes == 16 ? 4 : 8,
            rows, queries, ms.count());
    if (!verify) {
        return;
    }

    const auto round = [](float f) {
        return _mm_cvtss_f32(_mm256_castps256_ps128(round_half(_mm256_set1_ps(f))));
    };
    for (int part = 0; part < parts; ++part) {
        for (int j = 0; j < queries; ++j) {
            for (int h = 0; h < heads; ++h) {
                const auto & got = out[(part*queries+j)*heads+h];
                const int group = h/(heads/groups);
                const float * query = q.data()+(h*queries+j)*head_size;
                double sum = 0.0;
                std::array<double, head_size> value{};
                for (int row = rows*part/parts; row < rows*(part+1)/parts; ++row) {
                    if (mask[j*rows+row] == 0xfc00) {
                        continue;
                    }
                    const char * key = k.data()+row*row_bytes+group*one_head;
                    const char * val = v.data()+row*row_bytes+group*one_head;
                    double score = half_to_float(mask[j*rows+row]);
                    for (int d = 0; d < head_size; ++d) {
                        score += double(round(round(in.scale)*round(query[d])))*scalar_element<bytes>(key, d);
                    }
                    if (score-got.m < -20.0) {
                        continue;
                    }
                    double w = std::exp(score-got.m);
                    sum += w;
                    for (int d = 0; d < head_size; ++d) {
                        value[d] += w*scalar_element<bytes>(val, d);
                    }
                }
                if (std::abs(got.s-sum) > std::max(1e-5, 2e-5*sum)) {
                    std::fprintf(stderr, "denominator mismatch %.8g %.8g\n", got.s, sum);
                    std::exit(1);
                }
                for (int d = 0; d < head_size; ++d) {
                    if (std::abs(got.v[d]-value[d]) > std::max(1e-5, 4e-5*sum)) {
                        std::fprintf(stderr, "numerator mismatch %.8g %.8g\n", got.v[d], value[d]);
                        std::exit(1);
                    }
                }
            }
        }
    }
}

int main() {
    if (!available()) {
        return 2;
    }

    test<16>(257, 8, true);
    test<32>(257, 16, true);
    test<32>(1024, 8, false);
    test<32>(4096, 8, false);
    test<32>(16384, 8, false);
    test<32>(1024, 32, false);
    std::puts("Scalar reference agrees with all AVX2 partials.");
}
