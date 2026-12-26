#include "muse-term-pages.h"
#include <cassert>
#include <cstdio>
#include <random>
#include <set>

// Compare the rolling bit masks with a direct substring scan. No shared
// lookup, incremental matching state, or reuse of the production rankings.
static std::vector<int> reference(const std::vector<int> & text, int first, int limit) {
    const int begin = 4096/256;
    const int end = (first-8192)/256;
    std::vector<float> scores(end);
    std::set<int> singles;
    for (int length = 1; length <= 8; ++length) {
        const int extent = length == 1 ? 256 : 64;
        for (int back = 1; back + length - 1 <= extent; ++back) {
            const int start = first - back + 1 - length;
            if (length == 1 && !singles.insert(text[start]).second) continue;
            const auto q = text.begin() + start;
            if (std::any_of(q, q+length, [](int x) { return x < 0 || x >= 262144; })) continue;
            std::set<int> pages;
            for (int i = begin*256; i + length <= end*256; ++i) {
                if (text[i] == *q && std::equal(q, q+length, text.begin()+i)) {
                    pages.insert(i/256);
                    pages.insert((i+length-1)/256);
                }
            }
            const int freq = int(pages.size());
            if (freq < 1 || freq > std::max(4, (end-begin)/16)) continue;
            for (int page : pages) scores[page] += (length*64.0f/(64+back))/float(freq*freq);
        }
    }
    std::vector<int> ids;
    for (int p = begin; p < end; ++p) if (scores[p] > 0) ids.push_back(p);
    std::sort(ids.begin(), ids.end(), [&](int a, int b) {
        return scores[a] == scores[b] ? a > b : scores[a] > scores[b];
    });
    if (int(ids.size()) > limit) ids.resize(limit);
    return ids;
}

static void compare_to_reference() {
    constexpr int width = 73728;
    std::mt19937 rng(3423);
    for (int vocab : {8, 63, 187, 4096, 100000}) {
        const int first = width - 1 - int(rng()%255);
        std::vector<int> tokens(width);
        for (auto & value : tokens) value = int(rng()%vocab);
        for (int i = 0; i < 35; ++i) {
            const int past = (22+i*5)*256 - int(rng()%6);
            const int start = first - 8 - int(rng()%56);
            std::copy_n(tokens.begin()+start, 2+rng()%7, tokens.begin()+past);
        }
        tokens[first-22] = tokens[53*256] = -1;
        tokens[first-23] = tokens[137*256] = 262144;
        auto expected = reference(tokens, first, 16);
        muse_term_pages m;
        m.select(first, 8, width, 16, [&](int i) { assert(i < first); return tokens.at(i); });
        assert(int(expected.size()) == m.count && std::equal(expected.begin(), expected.end(), m.ids));
    }
}

int main() {
    compare_to_reference();
    constexpr int n = 131072;
    constexpr int first = n - 128;
    std::vector<int> history(n, 17);
    for (int i = 0; i < first; ++i) {
        history[i] = i % 11;
    }
    // Two high-frequency query terms and four rare terms on three pages.
    history[91*256+15] = history[first-24] = 2345;
    history[367*256+39] = history[first-43] = 6099;
    history[89*256+78] = history[first-54] = 8051;
    history[89*256+79] = history[first-55] = 8052;
    // Neither a future token, a permanently retained row nor an invalid
    // token can cause a priority page to be inserted.
    history[first+3] = history[61*256] = 11111;
    history[4] = history[first-11] = 55555;
    history[4*256] = history[first-5] = -1;
    history[first-7] = 9000000;
    history[first-2] = history[first-4096] = 71111;
    int reads = 0;
    auto token = [&](int row) {
        ++reads;
        assert(row >= 0 && row < first);
        return history[row];
    };
    muse_term_pages m;
    m.select(first, 8, n, 16, token);
    assert(m.count == 3 && m.ids[0] == 89 && m.ids[1] == 91 && m.ids[2] == 367);
    int before = reads;
    m.select(first+3, 7, n, 16, token);
    assert(reads == before);
    m.invalidate(first+1, 1);
    assert(m.count == 3);
    m.invalidate(89*256, 2);
    assert(m.count == 0);
    m.select(first, 8, n, 1, token);
    assert(m.count == 1 && m.ids[0] == 89);
    m.select(first, 64, n, 16, token);
    assert(m.count == 0);
    m.select(2048, 8, n, 16, token);
    assert(m.count == 0);
    m.select(first, 1, n, 16, token);
    assert(m.count == 3);
    m.invalidate(0, -1);
    assert(!m.count && m.anchor < 0);
    m.select(first, 1, n, 16, [](int) { return -1; });
    assert(!m.count);
    // Both tokens are common. Only the pair conveys information. The
    // match straddles a page boundary and must include both pages.
    for (int i = 0; i < n; ++i) history[i] = i % 4;
    history[111*256-1] = history[first-16] = 1;
    history[111*256] = history[first-15] = 3;
    m.reset();
    m.select(first, 1, n, 16, token);
    assert(m.count == 2 && m.ids[0] == 111 && m.ids[1] == 110);
    history[111*256] = -1;
    m.invalidate(111*256, 1);
    m.select(first, 1, n, 16, token);
    assert(m.count == 0);
    // An earlier continuation may rewind or replace the query.
    m.select(first-128, 2, n, 16, token);
    assert(m.count == 0 && m.anchor == first-128);
    m.select(first, 9, n, 16, token);
    assert(m.count == 0 && m.anchor == -1);
    std::puts("Token and phrase ranking, page boundaries, causality and invalidation passed.");
}

