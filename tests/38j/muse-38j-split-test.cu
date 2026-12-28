#include "ggml/src/ggml-cuda/muse-38j-split-merge.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

static void cuda_check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

static void check_merge(int slots) {
    constexpr int rows = 6;
    constexpr int dv = 128;
    constexpr int tile_width = dv + 2;
    constexpr double masked = -std::numeric_limits<double>::infinity();
    using logits = std::array<double, 3>;
    std::vector<logits> raw(size_t(slots)*rows, logits{masked, masked, masked});
    std::vector<float> state(raw.size()*tile_width, 0.0f);
    const auto value = [](int slot, int entry, int channel) {
        return ((19*slot + 7*entry + 3*channel)%67 - 33)/11.0;
    };

    for (int slot = 0; slot < slots; ++slot) {
        const double alternating = (slot%2 == 0 ? 1 : -1)*(slot%23);
        raw[slot*rows + 1] = {alternating, alternating - 1.0, alternating - 9.0};
        if (slot < (slots + 1)/2) {
            raw[slot*rows + 2] = {-10000.0 - slot, masked, -10008.0 - slot};
        } else {
            raw[slot*rows + 3] = {10000.0 + slot, 10000.0 + slot, masked};
        }
        raw[slot*rows + 4] = {slot%2 == 0 ? -10000.0 : 10000.0, masked, 0.0};
        raw[slot*rows + 5] = {0.0, 0.0, 0.0};

        for (int row = 0; row < rows; ++row) {
            const auto & scores = raw[slot*rows + row];
            auto * tile = state.data() + (slot*rows + row)*tile_width;
            const double maximum = *std::max_element(scores.begin(), scores.end());
            tile[0] = float(maximum);
            if (maximum == masked) continue;
            for (int entry = 0; entry < int(scores.size()); ++entry) {
                const double weight = std::exp(scores[entry] - maximum);
                tile[1] += float(weight);
                for (int channel = 0; channel < dv; ++channel) {
                    tile[2 + channel] += float(weight*value(slot, entry, channel));
                }
            }
        }
    }

    float * device_state = nullptr;
    float * device_output = nullptr;
    std::vector<float> output(size_t(rows)*dv);
    cuda_check(cudaMalloc(&device_state, state.size()*sizeof(float)));
    cuda_check(cudaMalloc(&device_output, output.size()*sizeof(float)));
    cuda_check(cudaMemcpy(device_state, state.data(), state.size()*sizeof(float), cudaMemcpyHostToDevice));
    muse38j_split::merge<<<rows, 128>>>(device_state, device_output, dv, slots);
    cuda_check(cudaGetLastError());
    cuda_check(cudaMemcpy(output.data(), device_output, output.size()*sizeof(float), cudaMemcpyDeviceToHost));
    cuda_check(cudaFree(device_output));
    cuda_check(cudaFree(device_state));

    for (int row = 0; row < rows; ++row) {
        double maximum = masked;
        for (int slot = 0; slot < slots; ++slot) {
            for (double score : raw[slot*rows + row]) maximum = std::max(maximum, score);
        }
        double mass = 0.0;
        std::array<double, dv> numerators{};
        if (maximum != masked) {
            for (int slot = 0; slot < slots; ++slot) {
                for (int entry = 0; entry < 3; ++entry) {
                    const double weight = std::exp(raw[slot*rows + row][entry] - maximum);
                    mass += weight;
                    for (int channel = 0; channel < dv; ++channel) {
                        numerators[channel] += weight*value(slot, entry, channel);
                    }
                }
            }
        }
        for (int channel = 0; channel < dv; ++channel) {
            const double expected = mass > 0.0 ? numerators[channel]/mass : 0.0;
            const double actual = output[row*dv + channel];
            if (!std::isfinite(actual) || std::abs(actual - expected) > 5e-6) {
                std::fprintf(stderr, "slots=%d row=%d channel=%d actual=%.9g expected=%.9g\n",
                    slots, row, channel, actual, expected);
                std::exit(1);
            }
        }
    }
}

int main() {
    check_merge(1);
    check_merge(33);
    check_merge(muse38j_split::max_slots);
    std::puts("Muse 38j split KV CUDA merge passed");
}
