#include "muse-38h-evidence.h"
#include "muse-38g-page-policy.h"

#include <array>
#include <cassert>
#include <limits>
#include <random>
#include <algorithm>
#include <vector>

static void test_surprise_pages() {
    muse38h::document_salience doc;
    std::array<float, 256> scores = {};
    scores[5] = 1.0f;
    scores[151] = scores[152] = 0.9f;
    scores[153] = 0.95f;
    scores[155] = 0.4f;
    scores[156] = -1.0f;
    scores[157] = std::numeric_limits<float>::infinity();
    scores[158] = std::numeric_limits<float>::quiet_NaN();
    scores[240] = 1.0f;
    doc.update(41, scores.data(), int(scores.size()));
    assert(doc.select(42, 16, 200, 64, 32).count == 0);
    const auto normal = doc.select(41, 16, 200, 64, 32);
    assert(normal.count == 4);
    assert(normal.ids[0] == 153);
    assert(normal.ids[1] == 151 && normal.ids[2] == 152 && normal.ids[3] == 155);
    assert(doc.select(41, 16, 200, 64, 62).count == 1);
    assert(doc.select(41, 16, 200, 64, 63).count == 0);
    assert(doc.select(41, 16, 200, 7, 0).count == 0);
    assert(doc.select(41, 16, 153, 32, 0).count == 2);
    doc.update(41, nullptr, 0);
    assert(doc.select(41, 16, 200, 64, 0).count == 0);
    doc.update(41, scores.data(), muse38h::salience_pages+1);
    assert(doc.select(41, 16, 200, 64, 0).count == 0);
}

static void test_evidence_bank() {
    using namespace muse_lc_pages;
    std::array<unsigned, max_pages/32> priority = {};
    const auto pin = [&](int page) { priority[page/32] |= 1u << (page%32); };
    pin(270);
    pin(264);
    std::array<int, ways> tags = {263, 240, -1, -1};
    int hand = 0;
    const int ids[] = {230, 260, 261, 262, 263, 264, 270, 285, 287};
    std::array<page_move, std::size(ids)> moves;
    dirty_range dirty;
    dirty.mark(240*page_rows+17, 1);
    const auto plan = [&] {
        moves.fill({-1, -1});
        plan_evidence_set(0, 1, ids, 0, int(std::size(ids)), 256*page_rows,
            285*page_rows, 288*page_rows, dirty, priority.data(), tags.data(), &hand, moves.data());
    };
    plan();
    assert(moves[4].hit == 0 && tags[0] == 263);
    assert(moves[5].fill >= 0 && moves[6].fill >= 0);
    assert(moves[5].fill != moves[6].fill);
    assert(moves[1].fill >= 0 && moves[2].fill == -1 && moves[3].fill == -1);
    assert(moves[0].fill == -1 && moves[7].fill == -1 && moves[8].fill == -1);
    assert(tags[moves[5].fill] == 264 && tags[moves[6].fill] == 270);
    plan();
    assert(moves[5].hit >= 0 && moves[6].hit >= 0);
    dirty = {};
    dirty.mark(264*page_rows, 1);
    plan();
    assert(moves[5].hit == -1 && moves[5].fill >= 0);
    assert(tags[moves[5].fill] == 264);
    dirty.mark(0, -1);
    plan();
    assert(moves[5].hit == -1 && moves[6].hit == -1);
}

// Mirror the GPU planner on multiple independent sets with changing
// selections, rewrites and full restores. Every hit must return the current
// version of the source page, and no concurrent fill may clobber that hit.
static void test_cache_coherence() {
    using namespace muse_lc_pages;
    constexpr int sets = 16, slots = sets*ways;
    std::array<int, slots> tags{}, cache{};
    std::array<int, sets> hands{};
    std::array<int, max_pages> version{};
    tags.fill(-1);
    std::mt19937 random(7359);
    int hits = 0;
    for (int round = 0; round < 256; ++round) {
        std::array<unsigned, max_pages/32> priority{};
        dirty_range dirty;
        if (round%31 == 0) {
            dirty.mark(0,-1);
            for (auto & v : version) ++v;
        } else {
            int pos = 260 + int(random()%93);
            dirty.mark(pos*page_rows+page_rows-1, 2);
            ++version[pos];
            ++version[pos+1];
        }
        std::vector<int> ids;
        for (int i = 254; i < 364; ++i) {
            if (random()%3 == 0) continue;
            ids.push_back(i);
            if (random()%2) priority[i/32] |= 1u << (i%32);
        }
        std::vector<page_move> moves(ids.size(), {-1,-1});
        const auto old_tags = tags;
        for (int j = 0; j < sets; ++j) {
            const int set = (j + round) % sets;
            plan_evidence_set(set, sets, ids.data(), 0, int(ids.size()),
                256*page_rows, 355*page_rows, 365*page_rows,
                dirty, priority.data(), tags.data(), hands.data(), moves.data());
        }
        std::array<bool, slots> in_use{};
        for (size_t i = 0; i < ids.size(); ++i) {
            const int key = ids[i], hit = moves[i].hit, fill = moves[i].fill;
            assert(hit < 0 || fill < 0);
            if (hit < 0 && fill < 0) continue;
            assert(key >= 256 && key < 355);
            const int slot = hit >= 0 ? hit : fill;
            assert(slot < slots && !in_use[slot] && tags[slot] == key);
            in_use[slot] = true;
            if (hit >= 0) {
                ++hits;
                assert(old_tags[hit] == key);
                assert(cache[hit] == version[key]);
            } else cache[fill] = version[key];
        }
    }
    assert(hits > 0);
}

int main() {
    test_surprise_pages();
    test_evidence_bank();
    test_cache_coherence();
}
