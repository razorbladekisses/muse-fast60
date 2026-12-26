#include "dflash2-shortlist.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>
#include <random>

int main() {
    using namespace muse_shortlist;
    std::array<std::int32_t, width> ids;
    std::array<float, width> logits;
    std::array<float, selected> result_ids, result_logits;
    std::array<int, width> ref, shuffled;
    std::iota(shuffled.begin(), shuffled.end(), 0);
    std::mt19937 rng(683);
    int widened = 0;
    int repeat = 0;
    for (int trial = 0; trial < 10000; ++trial) {
        std::shuffle(shuffled.begin(), shuffled.end(), rng);
        for (int i = 0; i < width; ++i) {
            ids[i] = 185000 + 41 * shuffled[i];
            logits[i] = -0.06f * shuffled[i];
        }
        settings config{(std::uint64_t(rng()) << 32) | rng(), rng(), 0.6f + 0.02f * (trial % 40), 4 + trial % 12};
        int depth = trial % 16;
        if (trial % 13 == 0) {
            config.temperature = std::numeric_limits<float>::quiet_NaN();
        }
        if (trial % 17 == 0) {
            config.keep = selected;
        }

        choose(ids.data(), logits.data(), config, depth, result_ids.data(), result_logits.data());

        const bool sampled = config.enabled() && depth > 0;
        std::iota(ref.begin(), ref.end(), 0);
        std::sort(ref.begin(), ref.end(), [&](int a, int b) { return logits[a] > logits[b]; });
        if (sampled) {
            const auto pos = config.position + std::uint32_t(depth - 1);
            auto probability = [&](int index) {
                return std::exp(double(logits[index]) / config.temperature) /
                    exponential_draw(config.key, pos, ids[index]);
            };
            std::sort(ref.begin() + config.keep, ref.end(), [&](int a, int b) {
                return probability(a) > probability(b);
            });
        }

        int seen_ids[selected] = {};
        for (int i = 0; i < selected; ++i) {
            assert(result_ids[i] == float(ids[ref[i]]));
            assert(result_logits[i] == logits[ref[i]]);
            assert(std::find(seen_ids, seen_ids + i, int(result_ids[i])) == seen_ids + i);
            seen_ids[i] = int(result_ids[i]);
            widened += shuffled[ref[i]] >= selected;
        }

        auto next_ids = result_ids;
        choose(ids.data(), logits.data(), config, depth + 1, result_ids.data(), result_logits.data());
        repeat += sampled && next_ids == result_ids;
    }
    assert(widened > 7000 && repeat < 1500);
    std::printf("10000 config/position comparisons passed, %d candidates recovered beyond raw top-16\n", widened);
}
