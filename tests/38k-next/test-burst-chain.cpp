// Generated rows exercise the same host checks used before committing a GPU chain.
#include "muse-38kn-burst-server.h"
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>

using namespace muse38kn_burst;
struct input { int32_t id; int32_t pos[1]; };

static void fresh_proposals() {
    namespace r = muse38kn_rounds;
    const auto ordinary = [](int32_t id) { return id != 42; };
    for (int width : {16, 32, 64}) {
        r::session plan{};
        std::vector<int> history(600, 200);
        history[88] = -2;
        history[89] = 42;
        history[90] = r::vocabulary;
        std::vector<input> tokens;
        std::vector<int> draft;
        for (int i = 0; i < width; ++i) {
            tokens.push_back({i + 100, {600 + i}});
            if (i) draft.push_back(i + 100);
            history.push_back(i + 100);
        }
        const auto prepare = [&](uint64_t request) {
            return prepare_session(plan, request, history, tokens, ordinary);
        };
        assert(!prepare(0));
        history.back() = -1;
        assert(!prepare(101));
        history.back() = tokens.back().id;
        history[600] = tokens[0].id = 42;
        assert(!prepare(101));
        history[600] = tokens[0].id = 100;
        assert(!prepare_session(plan, 101, std::vector<int>(width + 10), tokens, ordinary));
        constexpr int ptr = 12;
        // Multi-stage replacement where the second match uses the first
        // replacement's tail. The original proposal must not appear in history.
        for (int i = 0; i < 3; ++i) history[88 + ptr - 3 + i] = tokens[5 + i].id;
        for (int i = 0; i < width - 8; ++i) history[88 + ptr + i] = 700 + i;
        assert(prepare(101) && plan.request == 101 && plan.size == 512);
        for (int i = 0; i < 3; ++i) assert(plan.history[i] == -1);
        assert(plan.history[511] == 200);
        r::receipt actual{};
        actual.request = 101;
        std::copy_n(plan.inputs, width, actual.inputs);
        assert(valid_replacements(plan, actual, width));
        for (int i = 8; i < width; i += 8) {
            actual.changed |= 1u << (i / 8);
            actual.source[i/8] = ptr + i - 8;
            std::copy_n(plan.history + ptr + i - 8, 8, actual.inputs + i);
            assert(valid_replacements(plan, actual, i + 8));
            assert(!valid_replacements(plan, actual, i));
        }
        const auto before = draft;
        const auto forbid = [] { assert(false && "unverified KV publication"); return false; };
        auto reject = [&](const r::receipt & bad) {
            assert(!apply_replacements(plan, bad, width, draft, tokens, forbid));
            assert(before == draft);
            for (int i = 0; i < width; ++i) assert(tokens[i].id == plan.inputs[i]);
        };
        for (int i = 0; i < width; ++i) {
            auto bad = actual;
            bad.inputs[i]++;
            reject(bad);
        }
        for (int source : {-1, 0, 2, ptr + 1, 505, INT32_MAX}) {
            auto bad = actual;
            bad.source[1] = source;
            reject(bad);
        }
        auto bad = actual;
        bad.request = 100;
        reject(bad);
        bad = actual;
        bad.changed |= 1;
        reject(bad);
        bad = actual;
        bad.changed |= 1u << (width / 8);
        reject(bad);
        plan.history[ptr - 1]++;
        reject(actual);
        plan.history[ptr - 1]--;
        plan.history[ptr] = -1;
        bad = actual;
        bad.inputs[8] = -1;
        reject(bad);
        plan.history[ptr] = 700;
        // A stale draft or a partially rewritten batch cannot be published.
        draft.back()++;
        assert(!apply_replacements(plan, actual, width, draft, tokens, forbid));
        draft.back()--;
        assert(!apply_replacements(plan, actual, width, draft, tokens, [] { return false; }));
        assert(before == draft && tokens[8].id == plan.inputs[8]);
        assert(apply_replacements(plan, actual, width, draft, tokens, [] { return true; }));
        for (int i = 0; i < width; ++i) {
            assert(tokens[i].id == actual.inputs[i] && tokens[i].pos[0] == 600 + i);
            if (i) assert(draft[i - 1] == tokens[i].id);
        }
    }
}

int main() {
    fresh_proposals();
    for (int width : {16, 32, 64}) {
        std::vector<int> indices(width);
        std::iota(indices.begin(), indices.end(), 0);
        std::vector<int> draft(width - 1);
        std::iota(draft.begin(), draft.end(), 9);
        std::vector<input> tokens;
        std::vector<int32_t> positions;
        const int start = 32768 - width;
        for (int i = 0; i < width; ++i) {
            tokens.push_back({i + 8, {start + i}});
            positions.push_back(start + i);
        }
        const auto valid = [&] { return valid_chain(width, start, width, indices, draft, tokens); };
        assert(width_ok(width) && valid());
        assert(valid_chain(width, start, -1, indices, draft, tokens));
        assert(!valid_chain(width, start, width - 1, indices, draft, tokens));
        assert(!valid_chain(width, start + 1, width, indices, draft, tokens));
        assert(linear(positions.data(), width, start));
        for (int i = 0; i < width; ++i) {
            indices[i]++; assert(!valid()); indices[i]--;
            tokens[i].pos[0]++; assert(!valid()); tokens[i].pos[0]--;
            if (i > 0) {
                tokens[i].id++; assert(!valid()); tokens[i].id--;
            }
            positions[i]++; assert(!linear(positions.data(), width, start)); positions[i]--;
        }
        assert(checked_receipt(width, 0) == width);
        for (int i = 1; i <= width/rows; ++i) {
            const int bound = checked_receipt(width, rows*i);
            assert(bound == rows*i);
            const int visible = bound - 1;
            // Always have a next target token available for the final checked row.
            assert(visible >= 0 && visible <= int(draft.size()));
            assert(width - bound == int(draft.size()) - visible);
        }
        for (int bad : {-8, -1, 1, 7, width - 1, width + 8}) {
            bool caught = false;
            try { (void)checked_receipt(width, bad); }
            catch (const std::runtime_error &) { caught = true; }
            assert(caught);
        }
        dispatch_policy policy;
        assert(!policy.prefer(start, false, width));
        policy.observe(start, false, width, 100, width);
        assert(policy.prefer(start, false, width));
        for (int other : {16, 32, 64}) {
            if (other != width) assert(!policy.prefer(start, false, other));
        }
        // The device path must win on useful rows per round and remain bounded.
        for (int i = 0; i < 2; ++i) policy.observe(start, true, 1, 100, width);
        assert(!policy.prefer(start, false, width));
        assert(policy.prefer(start, true, width));
    }
    for (int invalid : {0, 1, 7, 8, 15, 24, 48, 63, 65}) {
        assert(!width_ok(invalid));
        assert(!dispatch_policy{}.prefer(100, true, invalid));
    }
    std::cout << "38k-next chain order, receipt bounds and width-aware dispatch passed\n";
}
