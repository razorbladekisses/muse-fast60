#include "muse-38e-suffix.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <iostream>
#include <random>
#include <vector>

using clock_type = std::chrono::steady_clock;

int main() {
    muse38e::suffix index;
    std::array<int32_t, 28> ids{};
    std::array<double, 28> scores{};
    const auto get = [&](const int32_t * extra = nullptr, std::size_t n = 0, int limit = 28) {
        return index.candidates(extra, n, ids.data(), scores.data(), limit);
    };
    assert(get() == 0);
    assert(get(nullptr, 0, 0) == 0);
    const int32_t small[]{1,2,3,101,102,103,104,0,1,2,3,201,202,1,2,3};
    index.reset(small, std::size(small));
    assert(get() == 2);
    assert(ids[0] == 201 && ids[1] == 101);
    assert(scores[0] == scores[1] && scores[0] > 0.0 && scores[0] < 1.0);
    assert(get(nullptr, 0, 1) == 1 && ids[0] == 201);
    assert(get(small + 3, 1) == 1 && ids[0] == 102);
    assert(get(small + 3, 3) == 1 && ids[0] == 104);
    index.append(101);
    assert(get() == 1 && ids[0] == 102);
    index.reset(nullptr, 0);
    assert(get() == 0);
    for (int32_t token : small) {
        index.append(token);
    }
    assert(get() == 2 && ids[0] == 201 && ids[1] == 101);

    // A unique continuation early in a 1M-token prompt survives lookup from the end.
    std::mt19937 rng(1729);
    std::vector<int32_t> long_prompt(1 << 20);
    for (int32_t & tok : long_prompt) {
        tok = static_cast<int32_t>((rng() % 200000) + 1);
    }
    const auto begin = clock_type::now();
    index.reset(long_prompt.data(), long_prompt.size());
    const auto built = clock_type::now();
    bool found_ancient = false;
    for (std::size_t pos : {900, 119000, 581000, 881000}) {
        for (std::size_t j = pos - 55; j < pos; ++j) {
            index.append(long_prompt[j]);
        }
        const int count = get();
        found_ancient |= (pos == 900 && count && ids[0] == long_prompt[pos] && scores[0] >= 0.65);
        assert(count && ids[0] == long_prompt[pos]);
        assert(scores[0] > 0.0 && scores[0] <= 1.0);
        assert(get(long_prompt.data() + pos, 7) >= 1 && ids[0] == long_prompt[pos + 7]);
    }
    assert(found_ancient);
    const auto before_queries = clock_type::now();
    int proposals = 0;
    for (int k = 0; k < 100000; ++k) {
        proposals += get(long_prompt.data() + 881000, k % 8, 2);
    }
    assert(proposals > 0);
    const auto queried = clock_type::now();

    index.reset(nullptr, 0);
    assert(get() == 0);
    for (int i = 0; i < 7000; ++i) {
        index.append(static_cast<int32_t>(i % 17));
    }
    assert(get() == 1 && ids[0] == 7000 % 17);

    std::cout << "Suffix tests passed\n"
              << "1M-token build " << std::chrono::duration<double, std::milli>(built - begin).count() << " ms\n"
              << "Mean query " << std::chrono::duration<double, std::micro>(queried - before_queries).count() / 100000.0
              << " microseconds\n";
}

