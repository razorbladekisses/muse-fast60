#include "ggml-cuda/muse-38kn-tune-policy.h"

#include <array>
#include <cassert>
#include <cstdio>
#include <limits>

using namespace muse38kn::tune;

int main() {
    constexpr int sm_count = 28;
    constexpr std::size_t max_shared = 48*1024;
    const shape up{6656, 19968, 16, 2};
    const shape down{19968, 6656, 64, 4};
    const shape output{6656, 202048, 7, 1};

    std::array<kernel,3> options{{
        {route::parent, 2, 5, 84, 0, 7680},
        {route::four_warps, 4, 4, 72, 0, 15360},
        {route::staged, 2, 5, 81, 0, 7680},
    }};
    assert(shape_index(up) != shape_index(down));
    assert(shape_index(output) >= 0);
    assert(shape_index({6656, 202049, 8, 1}) < 0);
    assert(shape_index({6656, 19968, 0, 1}) < 0);
    assert(wave_count(up, sm_count, options[0]) == 5);
    assert(wave_count(up, sm_count, options[1]) == 3);
    assert(wave_count(down, sm_count, options[0]) == 3);
    assert(wave_count({6656, 6656, 65, 4}, sm_count, options[0]) == 0);
    assert(wave_count({6656, 4128, 8, 1}, sm_count, options[1]) == 0);

    assert(choose(up, sm_count, max_shared, options, false, false) == route::parent);
    assert(choose(up, sm_count, max_shared, options, true, false) == route::four_warps);
    assert(choose(up, sm_count, max_shared, options, false, true) == route::staged);
    assert(choose(output, sm_count, max_shared, options, true, true) == route::four_warps);

    constexpr unsigned all = route_bit(route::parent) | route_bit(route::four_warps) | route_bit(route::staged);
    assert(live_candidates(up, sm_count, max_shared, options, route::four_warps, true, true) == all);
    assert(live_candidates(up, sm_count, max_shared, options, route::parent, false, true) ==
           (all & ~route_bit(route::four_warps)));
    assert(live_candidates({1, 19, 7, 1}, sm_count, max_shared, options, route::parent, true, true) == 0);

    options[1].local_bytes = 4;
    assert(!(live_candidates(up, sm_count, max_shared, options, route::parent, true, true) &
             route_bit(route::four_warps)));
    assert(choose(up, sm_count, max_shared, options, true, false) == route::parent);
    assert(choose(up, sm_count, max_shared, options, true, true) == route::staged);
    options[1].local_bytes = 0;
    options[1].shared_bytes = max_shared + 1;
    assert(choose(up, sm_count, max_shared, options, true, false) == route::parent);
    options[1].shared_bytes = 15360;
    options[1].resident_blocks = 2;
    assert(choose(up, sm_count, max_shared, options, true, false) == route::parent);
    options[2].registers = 85;
    assert(choose(up, sm_count, max_shared, options, false, true) == route::parent);
    assert(choose(up, 0, max_shared, options, true, true) == route::parent);
    const auto baseline = route::four_warps;
    live_trial trial;
    for (int sample = 0; sample < live_trial::sample_limit; ++sample) {
        // The resource choice is always first. Alternatives then use ordinary calls.
        auto decision = trial.next(baseline, all);
        assert(decision.sample && decision.path == baseline);
        trial.observe(decision.path, 0.060f);
        decision = trial.next(baseline, all);
        assert(decision.sample && decision.path == route::staged);
        trial.observe(decision.path, sample == 1 ? 0.190f : 0.042f);
        decision = trial.next(baseline, all);
        assert(decision.sample && decision.path == route::parent);
        trial.observe(decision.path, sample == 2 ? 0.007f : 0.078f);
    }
    auto decision = trial.next(baseline, all);
    assert(!decision.sample && decision.path == route::staged);
    decision = trial.next(baseline, all & ~route_bit(route::staged));
    assert(!decision.sample && decision.path == baseline);

    const auto test_margin = [=](float resource_ms, float alternative_ms) {
        live_trial close;
        constexpr unsigned candidates = route_bit(route::four_warps) | route_bit(route::staged);
        for (int sample = 0; sample < live_trial::sample_limit; ++sample) {
            close.observe(baseline, resource_ms);
            close.observe(route::staged, alternative_ms);
        }
        const auto picked = close.next(baseline, candidates);
        assert(!picked.sample && picked.path == baseline);
    };
    test_margin(0.010f, 0.009f); // Improvement below event jitter budget.
    test_margin(30.0f, 28.8f); // Improvement below relative threshold.

    live_trial failed;
    for (int sample = 0; sample < live_trial::attempt_limit; ++sample) {
        const auto attempt = failed.next(baseline, all & ~route_bit(route::parent));
        assert(attempt.sample);
        failed.observe(attempt.path, attempt.path == baseline ?
            std::numeric_limits<float>::quiet_NaN() : -1.0f);
    }
    for (int sample = 0; sample < live_trial::attempt_limit; ++sample) {
        const auto attempt = failed.next(baseline, all & ~route_bit(route::parent));
        assert(attempt.sample);
        failed.observe(attempt.path, 0.0f);
    }
    decision = failed.next(baseline, all & ~route_bit(route::parent));
    assert(!decision.sample && decision.path == baseline);
    std::puts("38k-next SM86 resource and live tuning policies passed");
}
