#include "ggml/src/ggml-cuda/dense-attention-policy.h"
#include "ggml/src/ggml-cuda/dense-refresh-evidence.h"

#include <cassert>
#include <cstdio>
#include <string_view>

using dense_attention::config;
using dense_attention::refresh_round_work;
using dense_attention::schedule;
using dense_attention::step;

static constexpr uint64_t request = 42;

static config test_settings() {
    config settings;
    settings.adaptive = true;
    settings.cost_aware = true;
    settings.initial = 2;
    settings.interval = 16;
    return settings;
}

static step round(schedule & policy, const config & settings, int64_t generated, int64_t full_us,
                  bool targeted = false, bool success = true, bool proven = true, bool complete = true,
                  bool stable = true, bool trusted = true) {
    auto state = policy.next(settings, request, -1, generated, 1);
    policy.begin_verify(state, trusted);
    if (targeted && state.sparse()) {
        state.targeted = true;
        state.rows = 0;
        state.refresh = true;
        state.deferred = false;
    }
    if (state.refresh && success && trusted) {
        policy.accept_evidence(generated, generated >= 32 && proven && complete && stable, complete && proven);
    }
    const refresh_round_work work{13, state.sparse() ? 13 : 0};
    policy.observe_cost(settings, state, success, proven, state.refresh ? full_us : 1'000, work);
    policy.finish_verify(success);
    return state;
}

static void cadence(int64_t full_us, int expected_interval) {
    const auto settings = test_settings();
    schedule policy;
    for (int tick = 1; tick <= 32; ++tick) {
        const auto outcome = round(policy, settings, tick, full_us);
        assert(outcome.refresh == (tick == 16 || tick == 32));
        assert(outcome.sparse() == (tick > settings.initial && !outcome.refresh));
    }
    assert(policy.costs.interval(1, settings.interval) == expected_interval);
    for (int tick = 33; tick <= 32 + expected_interval; ++tick) {
        const auto outcome = round(policy, settings, tick, full_us);
        assert(outcome.refresh == (tick == 32 + expected_interval));
        assert(outcome.deferred == (tick >= 48 && !outcome.refresh));
    }
}

static schedule calibrated(const config & settings) {
    schedule policy;
    for (int tick = 1; tick <= 43; ++tick) round(policy, settings, tick, 2'100);
    assert(policy.last_refresh == 32 && policy.evidence_stable);
    return policy;
}

static void targeted_refresh() {
    const auto settings = test_settings();
    auto policy = calibrated(settings);
    const auto targeted = round(policy, settings, 44, 2'100, true);
    assert(targeted.targeted && targeted.refresh && !targeted.sparse());
    assert(policy.last_refresh == 44);
    for (int tick = 45; tick <= 76; ++tick) {
        assert(round(policy, settings, tick, 2'100).refresh == (tick == 76));
    }

    for (int failure = 0; failure < 5; ++failure) {
        policy = calibrated(settings);
        const auto outcome = round(policy, settings, 44, 2'100, true, failure != 0, failure != 1,
                failure != 2, failure != 3, failure != 4);
        assert(outcome.refresh && policy.last_refresh == 32);
        const int expected_samples = failure == 3 ? 3 : 2;
        assert(policy.costs.estimates[0].full.samples == expected_samples);
    }

    policy = calibrated(settings);
    for (int tick = 44; tick <= 47; ++tick) assert(round(policy, settings, tick, 2'100).sparse());
    auto next = policy.next(settings, request, -1, 48, 1);
    assert(next.deferred);
    assert(policy.begin_verify(next, false));
    assert(next.refresh && !next.deferred);
    policy.finish_verify(false);
    assert(policy.last_refresh == 32 && !policy.evidence_stable);
    assert(round(policy, settings, 48, 2'100).refresh);

    next = policy.next(settings, request, -1, 4, 1);
    assert(!next.refresh && next.sparse());
    assert(policy.costs.estimates[0].full.samples == 0 && !policy.evidence_stable);
}

static void unreliable_samples() {
    dense_attention::refresh_cost_model costs;
    const int nominal = 16;
    for (int sample = 0; sample < 5; ++sample) {
        costs.record(8, false, 1'000);
        costs.record(16, true, 2'100);
    }
    assert(costs.interval(8, nominal) == nominal && costs.interval(16, nominal) == nominal);
    costs.record(8, true, 10'000'001);
    costs.record(8, true, 0);
    costs.record(-1, false, 1'000);
    assert(costs.estimates[7].full.samples == 0 && costs.interval(8, nominal) == nominal);
    costs.record(8, true, 2'100);
    assert(costs.interval(8, nominal) == nominal);
    costs.record(8, true, 2'100);
    costs.record(8, true, 9'000'000);
    assert(costs.interval(8, nominal) == nominal*2);
    assert(costs.estimates[7].full.microseconds == 2'625);
}

static void fallback_coverage() {
    const auto settings = test_settings();
    schedule policy;
    auto state = policy.next(settings, request, -1, 3, 1);
    assert(state.sparse());
    policy.begin_verify(state, true);
    policy.observe_cost(settings, state, true, true, 1'000, {13, 0});
    policy.observe_cost(settings, state, true, true, 1'000, {13, 12});
    policy.observe_cost(settings, state, true, true, 1'000, {13, 14});
    policy.observe_cost(settings, state, true, true, 1'000, {0, 0});
    assert(policy.costs.estimates[0].sparse.samples == 0);
    policy.observe_cost(settings, state, true, true, 1'000, {13, 13});
    assert(policy.costs.estimates[0].sparse.samples == 1);
    policy.finish_verify(true);

    state = policy.next(settings, request, -1, 16, 1);
    assert(state.refresh);
    policy.begin_verify(state, true);
    policy.accept_evidence(state.generated, false, true);
    policy.observe_cost(settings, state, true, true, 2'100, {13, 1});
    assert(policy.costs.estimates[0].full.samples == 0);
    policy.observe_cost(settings, state, true, true, 2'100, {13, 0});
    assert(policy.costs.estimates[0].full.samples == 1);
    policy.finish_verify(true);
}

static void retention() {
    // The aggregate distance is small but a high-salience page loses most of its mass.
    const float context[] = {0.26f, 0.08f, 0.22f, 0.22f, 0.22f};
    const float shifted[] = {0.26f, 0.03f, 0.24f, 0.24f, 0.23f};
    const float stable[] = {0.24f, 0.09f, 0.22f, 0.22f, 0.23f};
    assert(dense_attention::similar_refresh_mass(context, 5, shifted, 5));
    assert(!dense_attention::stable_retrieval_pages(context, 5, shifted, 5));
    assert(dense_attention::stable_retrieval_pages(context, 5, stable, 5));
}

int main(int argc, char ** argv) {
    if (argc == 2) {
        const bool expected = std::string_view(argv[1]) == "on";
        assert(dense_attention::settings().cost_aware == expected);
        return 0;
    }
    cadence(1'010, 16);
    cadence(1'400, 24);
    cadence(2'100, 32);
    targeted_refresh();
    unreliable_samples();
    fallback_coverage();
    retention();
    std::puts("38k-next refresh cost, evidence, and retry checks passed");
}
