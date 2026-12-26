#include "muse-38g-page-policy.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

using namespace muse_lc_pages;

int main() {
    static constexpr int sets = 8, slots = sets*ways;
    std::array<int, slots> tags, data;
    std::array<int, sets> hands{};
    std::array<int, max_pages> authority{};
    std::iota(authority.begin(), authority.end(), 2000);
    tags.fill(-1);
    data.fill(-1);
    std::mt19937 rng(12);
    dirty_range dirty;
    int any = 0;
    const auto evaluate = [&](const std::vector<int> & ids, int prefix, int hot_first, int hot_last) {
        const auto old_tags = tags;
        const auto old_data = data;
        std::vector<page_move> plan(ids.size(), {-1,-1});
        for (int set = 0; set < sets; ++set)
            plan_set(set, sets, ids.data(), 0, int(ids.size()), prefix, hot_first, hot_last, dirty,
                tags.data(), hands.data(), plan.data());
        std::array<bool, slots> reads{}, writes{};
        int hits = 0;
        for (size_t i = 0; i < ids.size(); ++i) {
            const auto move = plan[i];
            const int key = ids[i];
            if (move.hit >= 0) {
                assert(!reads[move.hit]);
                reads[move.hit] = true;
                assert(old_tags[move.hit] == key && old_data[move.hit] == authority[key]);
                assert(move.fill < 0);
                ++hits;
            }
            if (move.fill >= 0) {
                assert(!writes[move.fill]);
                writes[move.fill] = true;
                data[move.fill] = authority[key];
                assert(tags[move.fill] == key);
            }
        }
        for (int i = 0; i < slots; ++i) assert(!(reads[i] && writes[i]));
        dirty = {};
        return hits;
    };

    std::vector<int> fixed;
    for (int i = 1; i <= 96; ++i) fixed.push_back(i);
    assert(evaluate(fixed, 0, 0, 0) == 0);
    assert(evaluate(fixed, 0, 0, 0) == slots);
    // Editing a row inside a physical page prevents a stale cached hit.
    const int changed = tags[5];
    dirty.mark(changed*page_rows+31, 1);
    ++authority[changed];
    assert(evaluate(fixed, 0, 0, 0) == slots-1);
    assert(evaluate(fixed, 0, 0, 0) == slots);
    dirty.mark(0, -1);
    authority[changed] += 1;
    assert(evaluate(fixed, 0, 0, 0) == 0);

    for (int i = 0; i < 250; ++i) {
        const int first = int(rng()%120);
        const int span = 1+int(rng()%9);
        const int bytes = int(rng()%page_rows);
        dirty.mark(first*page_rows+bytes, span*page_rows);
        for (int p = first; p <= first+span; ++p) ++authority[p];
        std::vector<int> ids;
        for (int j = 0; j < 110; ++j) ids.push_back(int(rng()%133));
        std::sort(ids.begin(), ids.end());
        ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
        any += evaluate(ids, 7*page_rows, 122*page_rows, 133*page_rows);
    }
    assert(any > slots);
}
