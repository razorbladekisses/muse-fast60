#include "muse-38g-page-policy.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <random>
#include <vector>

using namespace muse_lc_pages;

static void admission() {
    std::array<int, ways> tags{300, 301, 302, -1};
    int hand = 1;
    const std::vector<int> ids{250, 302, 304, 305, 401, 405};
    const std::vector<int> previous{302, 304, 401, 405};
    std::vector<page_move> plan(ids.size(), {-1, -1});
    auto next = [&](dirty_range dirty) {
        plan.assign(ids.size(), {-1, -1});
        plan_repeated_set(0, 1, ids.data(), 0, int(ids.size()), 256*page_rows,
                400*page_rows, 406*page_rows, dirty, tags.data(), &hand,
                previous.data(), int(previous.size()), plan.data());
    };
    next({});
    assert(plan[1].hit == 2);
    assert(plan[2].fill == 3);
    assert(plan[3].fill == -1);
    assert(plan[0].fill == -1 && plan[4].fill == -1 && plan[5].fill == -1);
    next({});
    assert(plan[2].hit == 3 && plan[2].fill == -1);
    dirty_range overwritten;
    overwritten.mark(304*page_rows+37, 1);
    next(overwritten);
    assert(plan[2].hit == -1 && plan[2].fill >= 0);
    overwritten.mark(0, -1);
    next(overwritten);
    assert(plan[1].hit == -1 && plan[2].hit == -1);
}

static void rewrites_and_restore() {
    constexpr int sets = 15;
    constexpr int slots = sets*ways;
    std::array<int, slots> tags{}, values{};
    std::array<int, sets> hands{};
    std::array<int, max_pages> source{};
    tags.fill(-1);

    std::vector<int> previous;
    std::mt19937 random(20261226);
    int hits = 0, fills = 0, misses = 0;
    for (int round = 0; round < 512; ++round) {
        const int begin_hot = 380 + round % 11;
        dirty_range dirty;
        if (round % 31 == 0) {
            dirty.mark(0, -1);
            previous.clear();
            for (auto & gen : source) ++gen;
        } else {
            // Span two pages, as a rewrite can start midway through a page.
            const int key = 256 + int(random()%169);
            dirty.mark(key*page_rows+page_rows-1, 2);
            ++source[key];
            ++source[key+1];
        }

        std::vector<int> ids{250};
        for (int i = 256; i < 427; ++i) {
            if (random()%3) ids.push_back(i);
        }
        ids.push_back(4095);
        // A chunked gather counts only the compact history interval.
        const int first = 1;
        const int stop = int(ids.size())-1;
        std::vector<page_move> plan(ids.size(), {-1, -1});
        const auto before = tags;
        for (int offset = 0; offset < sets; ++offset) {
            plan_repeated_set((offset + round)%sets, sets, ids.data(), first, stop, 256*page_rows,
                    begin_hot*page_rows, (begin_hot+32)*page_rows, dirty, tags.data(), hands.data(),
                    previous.data(), int(previous.size()), plan.data());
        }

        assert(plan.front().hit == -1 && plan.front().fill == -1);
        assert(plan.back().hit == -1 && plan.back().fill == -1);
        std::array<bool, slots> touched{};
        for (int i = first; i < stop; ++i) {
            const int key = ids[i];
            const auto move = plan[i];
            assert(move.hit < 0 || move.fill < 0);
            const int slot = move.hit >= 0 ? move.hit : move.fill;
            if (slot < 0) {
                ++misses;
                continue;
            }
            assert(eligible(key, 256*page_rows, begin_hot*page_rows, (begin_hot+32)*page_rows));
            assert(slot < slots && tags[slot] == key && !touched[slot]);
            assert(unsigned(slot/ways) == hash_page(unsigned(key)) % unsigned(sets));
            touched[slot] = true;
            if (move.hit >= 0) {
                assert(before[slot] == key);
                assert(values[slot] == source[key]);
                ++hits;
            } else {
                assert(previous.empty() || std::binary_search(previous.begin(), previous.end(), key));
                values[slot] = source[key];
                ++fills;
            }
        }
        for (int key : tags) {
            if (key >= 0) assert(std::count(tags.begin(), tags.end(), key) == 1);
        }
        previous.assign(ids.begin()+first, ids.begin()+stop);
    }
    assert(hits > 0 && fills > 0 && misses > 0);
}

int main() {
    admission();
    rewrites_and_restore();
}
