#include "ggml/src/ggml-cuda/dense-attention-policy.h"
#include "ggml/src/ggml-cuda/dense-refresh-evidence.h"

#include <cassert>
#include <cstdio>
#include <limits>
#include <string_view>

using namespace dense_attention;

static step verified(schedule & controller, const config & settings, int64_t generated, int batch = 1) {
    auto next = controller.next(settings, 42, -1, generated, batch);
    assert(!controller.begin_verify(next, true));
    controller.finish_verify(true);
    return next;
}

static void baseline(config settings) {
    settings.adaptive = false;
    settings.initial = 2;
    settings.interval = 16;
    schedule controller;
    assert(controller.next(settings, 42, 4, 0, 4).observe);
    for (int tick = 1; tick <= 40; ++tick) {
        const auto next = controller.next(settings, 42, -1, tick, 1);
        assert(next.refresh == (tick % 16 == 0));
        assert(next.sparse() == (tick > 2 && tick % 16 != 0));
        assert(!next.deferred);
    }
}

static void adaptive(config settings) {
    settings.adaptive = true;
    settings.initial = 2;
    settings.interval = 16;
    schedule controller;
    for (int tick = 1; tick <= 64; ++tick) {
        const auto next = verified(controller, settings, tick);
        assert(next.refresh == (tick == 16 || tick == 32 || tick == 64));
        assert(next.deferred == (tick >= 48 && tick < 64));
        if (tick == 16 || tick == 32) controller.accept_evidence(tick, tick == 32);
    }
}

static void fallbacks(config settings) {
    settings.adaptive = true;
    settings.initial = 0;
    settings.interval = 16;
    schedule controller;
    for (int tick = 1; tick <= 47; ++tick) verified(controller, settings, tick);
    controller.accept_evidence(32, true);

    auto retry = controller.next(settings, 42, -1, 48, 1);
    assert(retry.sparse() && retry.deferred);
    const uint64_t epoch = controller.evidence_epoch;
    assert(controller.begin_verify(retry, false));
    assert(retry.refresh && !retry.sparse() && !retry.deferred);
    controller.finish_verify(true);
    assert(controller.evidence_epoch > epoch && !controller.evidence_stable);
    assert(controller.last_refresh == 32);

    retry = controller.next(settings, 42, -1, 48, 1);
    assert(retry.refresh);
    assert(!controller.begin_verify(retry, true));
    controller.finish_verify(false);
    assert(controller.last_refresh == 32 && !controller.evidence_stable);
    assert(verified(controller, settings, 48).refresh);

    const auto same = verified(controller, settings, 48);
    assert(same.sparse());
    assert(controller.verified_rounds == 0);
    controller.accept_evidence(48, true);
    const uint64_t restore_epoch = controller.evidence_epoch;
    assert(verified(controller, settings, 4).sparse());
    assert(controller.evidence_epoch > restore_epoch && !controller.evidence_stable);
    assert(!controller.next(settings, 0, -1, 0, 0).request);

    controller.accept_evidence(4, true);
    const auto new_request = controller.next(settings, 43, -1, 10, 1);
    assert(new_request.sparse() && !controller.evidence_stable && !controller.verified_rounds);
}

static void mutation_during_verification(config settings) {
    settings.adaptive = true;
    settings.initial = 0;
    settings.interval = 16;
    schedule controller;
    for (int tick = 1; tick <= 47; ++tick) verified(controller, settings, tick);
    controller.accept_evidence(32, true);
    auto next = controller.next(settings, 42, -1, 48, 1);
    assert(next.deferred && !controller.begin_verify(next, true));

    controller.forget_evidence();
    assert(controller.force_periodic(next));
    assert(next.refresh && !next.deferred && !next.sparse());
    controller.finish_verify(true);
    assert(controller.last_refresh == 48 && !controller.evidence_stable);
}

static void unstable_history(config settings) {
    settings.adaptive = true;
    settings.initial = 0;
    settings.interval = 16;
    schedule controller;
    for (int tick = 1; tick <= 16; ++tick) verified(controller, settings, tick, 8);
    assert(controller.wide);
    controller.accept_evidence(16, true);
    bool refreshed = false;
    for (int tick = 17; tick <= 24; ++tick) {
        const auto next = verified(controller, settings, tick, 8);
        assert(!next.deferred);
        if (next.refresh) refreshed = true;
    }
    assert(refreshed && controller.verified_rounds == 0);

    schedule missing_callback;
    for (int tick = 1; tick <= 16; ++tick) {
        const auto next = missing_callback.next(settings, 42, -1, tick, 8);
        assert(!next.deferred);
    }
    assert(missing_callback.wide);

    settings.interval = 0;
    schedule no_refresh;
    for (int tick = 1; tick <= 64; ++tick) {
        const auto next = verified(no_refresh, settings, tick);
        assert(next.sparse() && !next.refresh && !next.deferred);
    }
}

static void evidence() {
    const float before[] = {0.5f, 0.5f};
    const float stable[] = {0.47f, 0.50f, 0.03f};
    const float moved[] = {0.3f, 0.5f, 0.2f};
    const float bad[] = {0.5f, std::numeric_limits<float>::quiet_NaN()};
    const float zero[] = {0.0f, 0.0f};
    assert(valid_refresh_mass(before, 2) && valid_refresh_mass(stable, 3));
    assert(!valid_refresh_mass(bad, 2) && !valid_refresh_mass(zero, 2));
    assert(similar_refresh_mass(before, 2, stable, 3));
    assert(!similar_refresh_mass(before, 2, moved, 3));
    assert(!similar_refresh_mass(stable, 3, before, 2));
    assert(!stable_refresh_coverage(0, 0, 0));
    assert(!stable_refresh_coverage(4, 3, 3));
    assert(!stable_refresh_coverage(4, 4, 3));
    assert(stable_refresh_coverage(4, 4, 4));

    assert(touches_refresh_frontier(4096, 0, -1));
    assert(touches_refresh_frontier(4096, 4095, 1));
    assert(!touches_refresh_frontier(4096, 4096, 64));
    assert(!touches_refresh_frontier(4096, 4095, 0));

    const int moved_anchor = verified_refresh_frontier(4096, 8, 4096, 4112, 8, maximum_rows);
    assert(moved_anchor == 4112);
    assert(touches_refresh_frontier(moved_anchor, 4111, 1));
    assert(!touches_refresh_frontier(moved_anchor, 4112, 1));
    assert(!verified_refresh_frontier(4096, 8, 4095, 4096, 8, maximum_rows));
    assert(!verified_refresh_frontier(4096, 8, 4096, 4095, 8, maximum_rows));
    assert(!verified_refresh_frontier(4096, 8, 4096, 4112, 4, maximum_rows));
    assert(!verified_refresh_frontier(4096, 8, 4096, maximum_rows+1, 8, maximum_rows));
    assert(!verified_refresh_frontier(0, 8, 4096, 4112, 8, maximum_rows));
}

int main(int argc, char ** argv) {
    if (argc == 2) {
        const std::string_view expectations(argv[1]);
        assert(adaptive_refresh_enabled() == (expectations != "off"));
        assert(validate_refresh() == (expectations == "validate"));
        return 0;
    }
    baseline(config{});
    adaptive(config{});
    fallbacks(config{});
    mutation_during_verification(config{});
    unstable_history(config{});
    evidence();
    std::puts("38j refresh schedule, capture evidence and rollback checks passed");
}
