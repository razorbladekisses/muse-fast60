#include "muse-draft.h"
#include "muse-question.h"

#include <array>
#include <cassert>
#include <cstring>
#include <stdexcept>
#include <vector>

using muse_draft::policy;
using namespace muse_question;

static std::vector<std::array<int64_t, 4>> calls;
static void mock(uint64_t id, int64_t left, int64_t generated, int32_t tokens) {
    calls.push_back({int64_t(id), left, generated, tokens});
}

int main(int argc, char ** argv) {
    if (argc > 1) {
        assert(min_context() == std::atoi(argv[1]));
        return 0;
    }

    policy low;
    assert(low.depth(7, 0, 2) == 0);
    assert(low.depth(7, 4, 6) == 0);
    assert(low.depth(7, 3, 6) == 6);
    for (int i = 0; i < policy::probe_rounds; ++i) {
        assert(low.depth(7, 0, 32) == 7);
        low.observe(7, 7, i % 3, 7, 58000);
    }
    for (int i = 0; i < policy::short_rounds; ++i) {
        assert(low.depth(7, 0, 32) == 3);
        low.observe(3, 3, i % 3, 7, 38000);
    }
    assert(low.depth(7, 0, 32) == 7);
    assert(low.depth(2, 0, 32) == 0);

    policy slow_short;
    for (int i = 0; i < policy::probe_rounds; ++i) {
        slow_short.observe(7, 7, 1, 7, 58000);
    }
    for (int i = 0; i < policy::probe_rounds; ++i) {
        assert(slow_short.depth(7, 0, 32) == 3);
        slow_short.observe(3, 3, 1, 7, 65000);
    }
    for (int i = 0; i < policy::retry_rounds; ++i) {
        assert(slow_short.depth(7, 0, 32) == 7);
        slow_short.observe(7, 7, 1, 7, 58000);
    }
    assert(slow_short.depth(7, 0, 32) == 7);

    policy high;
    for (int i = 0; i < 100; ++i) {
        assert(high.depth(7, 0, 32) == 7);
        high.observe(7, 7, 5 + i % 3, 7, 58000);
    }

    policy ladder;
    for (int i=0; i<8; ++i) {
        assert(ladder.depth(15, 0, 32) == 7);
        ladder.observe(7, 7, 5 + i % 3, 15, 58000);
    }
    assert(ladder.depth(15, 0, 9) == 7);
    for (int i=0; i<32; ++i) {
        assert(ladder.depth(15, 0, 32) == 15);
        ladder.observe(15, 15, 9, 15, 79000);
    }
    for (int i=0; i<16; ++i) ladder.observe(15, 15, 1, 15, 79000);
    assert(ladder.depth(15, 0, 32) == 7);
    for (int i=0; i<18; ++i) {
        assert(ladder.depth(15, 0, 32) == 7);
        ladder.observe(7, 7, 7, 15, 58000);
    }
    policy expensive;
    for (int i=0; i<8; ++i) expensive.observe(7,7,6,15,60000);
    for (int i=0; i<16; ++i) expensive.observe(15,15,9,15,135000);
    assert(expensive.depth(15,0,32) == 7);

    assert(chunk(128, 192) == 64);
    assert(chunk(128, 128) == 8);
    assert(chunk(4, 4) == 4);
    assert(chunk(9, 8) == 9);

    {
        attention_phase disabled(nullptr, 17, 128, 0, 8);
        assert(calls.empty());
    }
    try {
        attention_phase processing(mock, 17, 128, 0, 8);
        assert((calls.back() == std::array<int64_t, 4>{17, 128, 0, 8}));
        throw std::runtime_error("decode failed");
    } catch (const std::runtime_error &) {}
    assert((calls.back() == std::array<int64_t, 4>{0, -1, 0, 0}));
    {
        attention_phase generating(mock, 17, -1, 16, 4);
        assert((calls.back() == std::array<int64_t, 4>{17, -1, 16, 4}));
    }
    assert((calls.back() == std::array<int64_t, 4>{0, -1, 0, 0}));
    assert(calls.size() == 4);
}
