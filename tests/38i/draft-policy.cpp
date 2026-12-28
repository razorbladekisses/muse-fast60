#include "muse-38i-draft-mask.h"

#include <cassert>

using namespace muse38i::draft;

static void test_boundaries() {
    assert(question_start(min_context, -1) == -1);
    for (const int n : {253952, 516096, 1040384}) {
        const int start = n - question_window;
        assert(question_start(n, -1) == start);
        assert(question_start(n, n - 53) == n - 53);
        assert(question_start(n, n) == start);
        assert(question_start(n, start - 1) == start);
        assert(!eligible(n - 1, n, start));
        assert(eligible(n, n, start));
        assert(eligible(n + max_generated - 1, n, start));
        assert(!eligible(n + max_generated, n, start));
        assert(!eligible(n, n, -1));
        assert(!eligible(n, n, n));
        assert(bias(start - 1, start) == old_history_bias);
        assert(bias(start, start) == 0.f);
        assert(bias(n + 7, start) == 0.f);
        assert(bias(0, -1) == 0.f);
    }

    int cache1 = 1, cache2 = 2;
    const auto * draft_cache = reinterpret_cast<const llama_kv_cache *>(&cache1);
    const auto * target_cache = reinterpret_cast<const llama_kv_cache *>(&cache2);
    active_hint = {draft_cache, 123};
    assert(question_start_for_cache(draft_cache) == 123);
    assert(question_start_for_cache(target_cache) == -1);
    active_hint = {};
    assert(question_start_for_cache(draft_cache) == -1);
}

static void test_feedback() {
    policy alignment{};
    assert(!alignment.begin(0));
    assert(!alignment.accept(0));
    assert(!alignment.begin(16));
    assert(!alignment.accept(0));
    assert(!alignment.begin(7));
    assert(!alignment.accept(8));
    assert(!alignment.accept(2));
    assert(!alignment.begin(7));
    alignment.discard();
    assert(!alignment.accept(0));
    assert(alignment.widths[6].progress == 0);

    for (int i = 0; i < band::pairs * 2; ++i) {
        const bool is_biased = alignment.begin(7);
        assert(is_biased == (((i ^ (i >> 1)) & 1) != 0));
        assert(alignment.accept(is_biased ? 6 : 2));
        assert(!alignment.begin(15));
        // Depth 15 has few credited rounds. Trying another width does not
        // inherit a choice learned with seven proposals.
        alignment.discard();
    }
    assert(alignment.native_rounds == band::pairs);
    assert(alignment.biased_rounds == band::pairs);
    assert(alignment.widths[6].prefer_bias);
    assert(!alignment.widths[14].prefer_bias);
    for (int i = 0; i < band::hold_rounds; ++i) {
        assert(alignment.begin(7));
        assert(alignment.accept(3));
    }
    for (int i = 0; i < band::pairs * 2; ++i) {
        const bool is_biased = alignment.begin(7);
        assert(alignment.accept(is_biased ? 2 : 6));
    }
    assert(!alignment.widths[6].prefer_bias);
    assert(!alignment.begin(7));
    assert(alignment.accept(3));

    alignment = {};
    for (int i = 0; i < band::pairs * 2; ++i) {
        alignment.begin(7);
        assert(alignment.accept(1));
    }
    assert(!alignment.begin(7));
    assert(alignment.widths[6].hold == band::hold_rounds);
}

int main() {
    test_boundaries();
    test_feedback();
}
