// Exercise the prompt gate with the server's real question chunker. These
// batches carry only integer IDs, matching the fields used by llama_batch_ext.
#include "muse-38h-reader.h"
#include "muse-question.h"

#include <array>
#include <cassert>
#include <numeric>
#include <set>
#include <vector>

namespace {
struct row {
    int32_t id = 0;
    std::array<int32_t, 4> pos{};
    std::set<int> seq_ids{0};
    bool has_embd = false;
    bool has_state = false;
    int embd_row = -1;
    int state_row = -1;
    int span = 0;
    int attn_scope = 0;
};
struct batch {
    std::vector<row> tokens;
    int n_embd = 0;
    std::vector<int> span_types;
};

void slices() {
    using namespace muse38h;
    std::vector<int32_t> prompt(history::max_tokens);
    for (int i = 0; i < int(prompt.size()); ++i) prompt[i] = i % 140003;
    batch b;
    for (int n : {65537, 262144, 524288, history::max_tokens}) {
        for (int start : {0, n - 1281, n - 128, n - 1}) {
            int seen_tail = 0;
            for (int at = start; at < n;) {
                int rows = muse_question::chunk((std::min)(n-at, 512), n-at);
                assert(rows > 0 && rows <= 512 && rows <= n-at);
                b.tokens.resize(rows);
                for (int i = 0; i < rows; ++i) {
                    b.tokens[i].pos[0] = at+i;
                    b.tokens[i].id = prompt[at+i];
                }
                assert(matches_prompt(b, prompt.data(), n, n-at));
                if (n-at <= muse_question::tail) {
                    assert(rows <= muse_question::width);
                    seen_tail += rows;
                } else {
                    assert(n-at-rows >= muse_question::tail);
                }
                at += rows;
            }
            assert(seen_tail == (std::min)(n-start, muse_question::tail));
        }
    }
}

void unsafe_inputs() {
    using namespace muse38h;
    int32_t prompt[] = {10, 22, 31};
    batch b;
    assert(!matches_prompt(b, prompt, 3, 2));
    b.tokens.resize(2);
    for (int i = 0; i < 2; ++i) {
        b.tokens[i].pos[0] = i+1;
        b.tokens[i].id = prompt[i+1];
    }
    assert(matches_prompt(b, prompt, 3, 2));
    assert(!matches_prompt(b, nullptr, 3, 2));
    assert(!matches_prompt(b, prompt, history::max_tokens + 1, 2));
    for (int left : {-1, 0, 1, 3, 4}) assert(!matches_prompt(b, prompt, 3, left));
    auto reject = [&](auto edit) {
        batch copy = b;
        edit(copy, copy.tokens.back());
        assert(!matches_prompt(copy, prompt, 3, 2));
    };
    reject([](batch &, row & t){ t.seq_ids.insert(1); });
    reject([](batch &, row & t){ t.seq_ids = {1}; });
    reject([](batch &, row & t){ --t.id; });
    reject([](batch &, row & t){ --t.pos[0]; });
    reject([](batch &, row & t){ t.has_embd = true; });
    reject([](batch &, row & t){ t.has_state = true; });
    reject([](batch &, row & t){ t.embd_row = 0; });
    reject([](batch &, row & t){ t.state_row = 0; });
    reject([](batch &, row & t){ t.attn_scope = 1; });
    reject([](batch &, row & t){ t.span = 1; });
    reject([](batch & input, row &){ input.n_embd = 1; });
    reject([](batch & input, row &){ input.span_types = {1}; });
}
}

int main() {
    slices();
    unsafe_inputs();
}
