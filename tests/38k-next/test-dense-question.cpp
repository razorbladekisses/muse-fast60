#include "dense-attention-policy.h"
#include "muse-38kn-question.h"
#include "muse-question.h"

#include <array>
#include <cassert>
#include <cstdio>

namespace {
namespace question = muse38kn::question;

void chunks() {
    for (int window = 8; window <= 128; window += 8) {
        for (int remaining = 1; remaining <= 128; ++remaining) {
            for (int limit = 8; limit <= 32; ++limit) {
                const int tile = question::tile(remaining, remaining, limit, window);
                const int old = muse_question::chunk(remaining, remaining);
                assert(tile >= old && tile <= remaining && tile <= limit);
                if (remaining > window) {
                    assert(tile == old);
                } else if (tile > old) {
                    assert(tile % 8 == 0);
                }
            }
        }
    }
    assert(muse_question::chunk(512, 612) == 484);
    assert(muse_question::chunk(7, 32, 32) == 7);
    assert(muse_question::chunk(8, -1, 32) == 8);
    dense_attention::schedule phase;
    dense_attention::config cfg;
    cfg.window = 64;
    const auto last = phase.next(cfg, 1, 32, 0, 32);
    assert(last.observe == muse38kn::enabled(21));
    const auto before = phase.next(cfg, 1, 65, 0, 8);
    assert(!before.observe);
    const auto verify = phase.next(cfg, 1, -1, 1, 16);
    assert(!verify.observe);
    assert(!phase.next(cfg, 0, 8, 0, 8).observe);
}

void samples() {
    assert(question::observe(8, 8).count() == 0);
    assert(question::observe(33, 8).count() == 0);
    assert(question::observe(24, 0).count() == 0);
    for (int queries = 9; queries <= 32; ++queries) {
        for (int keep = 1; keep <= 8; ++keep) {
            const auto selected = question::observe(queries, keep);
            int total = 0;
            for (int first = 0, group = 0; first < queries; first += 8, ++group) {
                const int end = std::min(queries, first + 8);
                const int begin = std::max(first, end-keep);
                assert(selected.group_size(group) == end-begin);
                for (int at = begin; at < end; ++at) assert(selected.query(total++) == at);
            }
            assert(selected.groups() == (queries+7)/8);
            assert(selected.count() == total);
        }
    }
}

void stage_dependencies() {
    // Simulate in-flight asynchronous reads. A later copy into a staging
    // slot still needs its latest event after any resident strips.
    for (unsigned resident_pattern = 0; resident_pattern < (1u << 12); ++resident_pattern) {
        std::array<int, 3> staged{-1, -1, -1};
        std::array<int, 3> consumed{-1, -1, -1};
        int computed = 0;
        bool mapped_resident_mapped = false;
        const auto resident = [&](int i) { return (resident_pattern & (1u << i)) != 0; };
        question::triple_strips(12, resident,
                [&](int index, int slot, bool wait) {
                    assert(!resident(index));
                    assert(wait == (staged[slot] >= 0));
                    if (wait) {
                        assert(consumed[slot] == staged[slot]);
                        if (index - staged[slot] == 6 && resident(index-3)) mapped_resident_mapped = true;
                    }
                    staged[slot] = index;
                },
                [&](int index, int slot, bool direct) {
                    assert(index == computed++ && direct == resident(index));
                    if (!direct) {
                        assert(staged[slot] == index);
                        consumed[slot] = index;
                    }
                });
        assert(computed == 12);
        if (resident_pattern == (1u << 3)) assert(mapped_resident_mapped);
    }
}

void pipeline() {
    constexpr size_t page_bytes = 2*144*256;
    for (size_t workspace = 0; workspace <= (64u << 20); workspace += 123456) {
        for (int history : {1, 32, 256, 1024, 4096}) {
            const auto eager = question::staging(workspace, page_bytes, history, false, true);
            const auto baseline = question::staging(workspace, page_bytes, history, true, false);
            const auto candidate = question::staging(workspace, page_bytes, history, true, true);
            assert(eager.buffers == 1 && baseline.buffers == 2);
            assert(eager.pages <= 256 && baseline.pages <= 256 && candidate.pages <= 256);
            assert(workspace >= eager.buffers*eager.pages*page_bytes);
            assert(workspace >= baseline.buffers*baseline.pages*page_bytes);
            assert(workspace >= candidate.buffers*candidate.pages*page_bytes);
            if (candidate.buffers == 3) {
                assert(candidate.pages*4 >= baseline.pages*3);
                assert(history > 2*baseline.pages);
            } else {
                assert(candidate.buffers == 2 && candidate.pages == baseline.pages);
            }
        }
    }
    assert(question::staging(58u << 20, page_bytes, 4096, true, true).buffers == 3);
    assert(question::staging(58u << 20, 0, 4096, true, true).buffers == 0);

    const std::array<char, 128> prefix{};
    const std::array<char, 64> ring{};
    const auto at = [&](int row, int count) {
        return question::resident(prefix.data(), 32, ring.data(), 16, 30, 46, row, count, 4);
    };
    assert(at(28, 4) == prefix.data() + 112);
    assert(!at(30, 4)); // Prefix and ring overlap.
    assert(at(32, 14) == ring.data());
    assert(at(34, 4) == ring.data() + 8);
    assert(!at(34, 13));
    assert(!at(48, 1));
    assert(!at(INT32_MAX, 2));
    assert(!question::resident(nullptr, 0, ring.data(), 16, 14, 25, 15, 2, 4));
    assert(question::resident(nullptr, 0, ring.data(), 16, 14, 25, 16, 9, 4) == ring.data());
}
} // namespace

int main() {
    chunks();
    samples();
    stage_dependencies();
    pipeline();
    std::puts("38k-next question tiles, observation groups and KV staging passed");
}
