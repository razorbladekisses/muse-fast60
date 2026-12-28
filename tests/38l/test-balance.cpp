#include "muse-38l-balance.h"

#include <cassert>
#include <limits>

namespace {

constexpr int ffn = 19968;
constexpr int query = 4096;
constexpr int hidden = 6656;
constexpr int tile = muse38l::balance::alignment;

void defaults_and_bounds() {
    muse38l::balance policy;
    assert(policy.choose(ffn, 8, 38, ffn) == 7680);
    assert(policy.choose(query, 16, 38, query) == 1536);
    assert(policy.choose(hidden, 256, 38, hidden) == 2560);

    for (const int total : {ffn, query, hidden}) {
        for (int percent = 15; percent <= 50; ++percent) {
            for (int cap = 0; cap <= total; cap += 213) {
                const int result = policy.choose(total, 512, percent, cap);
                if (cap < tile) {
                    assert(result == 0);
                } else {
                    assert(result >= tile && result <= cap && result <= total - tile);
                    assert(result % tile == 0 && (total - result) % tile == 0);
                }
            }
        }
    }

    assert(policy.choose(5000, 8, 38, ffn) == 0);
    assert(policy.choose(ffn, 0, 38, ffn) == 0);
    assert(policy.choose(ffn, 513, 38, ffn) == 0);
    assert(policy.choose(ffn, 8, 14, ffn) == 0);
    assert(policy.choose(ffn, 8, 51, ffn) == 0);
    assert(policy.choose(ffn, 8, 38, -1) == 0);
}

void balanced() {
    muse38l::balance policy;
    const int start = policy.choose(ffn, 8, 38, ffn);
    for (int i = 0; i < 96; ++i) {
        const float jitter = i % 2 == 0 ? 0.01f : -0.01f;
        policy.observe(ffn, 8, start, 3.0f + jitter, 3.0f - jitter);
        assert(policy.choose(ffn, 8, 38, ffn) == start);
    }
}

void adaptation_and_stale_samples() {
    muse38l::balance policy;
    const int start = policy.choose(ffn, 8, 38, ffn);
    for (int i = 0; i < 15; ++i) {
        policy.observe(ffn, 8, start, 8.0f, 2.0f);
        assert(policy.choose(ffn, 8, 38, ffn) == start);
    }
    policy.observe(ffn, 8, start, 8.0f, 2.0f);
    assert(policy.choose(ffn, 8, 38, ffn) == start + tile);

    for (int i = 0; i < 64; ++i) {
        policy.observe(ffn, 8, start, 0.5f, 8.0f);
    }
    assert(policy.choose(ffn, 8, 38, ffn) == start + tile);
    assert(policy.choose(ffn, 16, 38, ffn) == start);
    assert(policy.choose(hidden, 8, 38, hidden) == 2560);

    for (int i = 0; i < 256; ++i) {
        const int secondary = policy.choose(ffn, 8, 38, ffn);
        policy.observe(ffn, 8, secondary, 8.0f, 0.5f);
    }
    assert(policy.choose(ffn, 8, 38, ffn) == start + 4 * tile);
    for (int i = 0; i < 256; ++i) {
        const int secondary = policy.choose(ffn, 8, 38, ffn);
        policy.observe(ffn, 8, secondary, 0.5f, 8.0f);
    }
    assert(policy.choose(ffn, 8, 38, ffn) == start - 5 * tile);
    assert(policy.choose(ffn, 8, 38, 3901) == 3840);
    assert(policy.choose(ffn, 8, 38, ffn) == start);
}

void converges_for_throughput_and_link_cost() {
    muse38l::balance policy;
    constexpr float local_rate = 5.4f;
    constexpr float remote_rate = 4.4f;
    constexpr float link_cost = 0.7f;

    for (int sample = 0; sample < 320; ++sample) {
        const int secondary = policy.choose(ffn, 256, 38, ffn);
        const float local = float(ffn - secondary) / (local_rate * 1000.0f);
        const float remote = float(secondary) / (remote_rate * 1000.0f) + link_cost;
        policy.observe(ffn, 256, secondary, local, remote);
    }
    const int converged = policy.choose(ffn, 256, 38, ffn);
    const float exact = (ffn - link_cost * local_rate * 1000.0f) / (1 + local_rate / remote_rate);
    assert(converged < 7680 && std::abs(float(converged) - exact) < tile);
    for (int sample = 0; sample < 64; ++sample) {
        const float local = float(ffn - converged) / (local_rate * 1000.0f);
        const float remote = float(converged) / (remote_rate * 1000.0f) + link_cost;
        policy.observe(ffn, 256, converged, local, remote);
        assert(policy.choose(ffn, 256, 38, ffn) == converged);
    }
}

void invalid_timings() {
    muse38l::balance policy;
    const int start = policy.choose(query, 1, 38, query);
    for (int i = 0; i < 64; ++i) {
        policy.observe(query, 1, start, std::numeric_limits<float>::infinity(), 0.1f);
        policy.observe(query, 1, start, 0.1f, std::numeric_limits<float>::quiet_NaN());
        policy.observe(query, 1, start, 20.0f, -0.1f);
        policy.observe(query, 1, start, 0.0f, 20.0f);
        policy.observe(query, 1, start, 0.002f, 0.0001f);
    }
    assert(policy.choose(query, 1, 38, query) == start);
}

void capacity_and_prefill_buckets() {
    muse38l::balance policy;
    const int start = policy.choose(ffn, 64, 38, ffn);
    for (int i = 0; i < 16; ++i) {
        policy.observe(ffn, 49, start, 8.0f, 2.0f);
    }
    assert(policy.choose(ffn, 64, 38, ffn) == start + tile);
    assert(policy.choose(ffn, 65, 38, ffn) == start);
    for (int i = 0; i < 64; ++i) {
        const int secondary = policy.choose(ffn, 256, 50, 11537);
        policy.observe(ffn, 256, secondary, 8.0f, 0.5f);
        assert(secondary == ffn / 2);
    }
}

} // namespace

int main() {
    defaults_and_bounds();
    balanced();
    adaptation_and_stale_samples();
    converges_for_throughput_and_link_cost();
    invalid_timings();
    capacity_and_prefill_buckets();
}
