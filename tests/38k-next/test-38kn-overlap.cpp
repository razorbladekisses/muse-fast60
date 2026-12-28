#include "muse-38g-overlap-batch.h"

#include <cassert>
#include <cstdio>
#include <vector>

namespace {

struct token {
    int id;
    int pos[1];
    bool output;
};

struct batch {
    std::size_t n_tokens_max = 16;
    int n_vocab = 202048;
    int n_seq_max = 1;
    std::vector<token> tokens;

    int add_token(int id) {
        tokens.push_back({id, {0}, false});
        return int(tokens.size()) - 1;
    }
};

} // namespace

int main() {
    using muse38g::accepts_prepared_width;
    assert(accepts_prepared_width(16, 16, 16, false));
    assert(accepts_prepared_width(16, 8, 8, false));
    assert(!accepts_prepared_width(16, 16, 8, false));
    assert(accepts_prepared_width(16, 16, 8, true));
    assert(!accepts_prepared_width(16, 16, 4, true));
    assert(!accepts_prepared_width(8, 16, 16, true));
    assert(!accepts_prepared_width(16, 8, 0, true));

    batch b;
    constexpr int first = 1'040'512;
    int ids[16] = {42, 103, 102, 57, 43, 21, 99, 18,
                   112, 57, 32, 42, 67, 13, 99, 51};
    assert(muse38g::prepare_verify_batch(&b, first, ids[0], 16));
    ids[7] = -1;
    assert(!muse38g::bind_verify_batch(&b, ids, 8));
    assert(b.tokens.size() == 16 && b.tokens[1].id == ids[0]);
    ids[7] = 20;
    assert(muse38g::bind_verify_batch(&b, ids, 8));
    assert(b.tokens.size() == 8);
    for (int i = 0; i < 8; ++i) {
        assert(b.tokens[i].id == ids[i] && b.tokens[i].pos[0] == first + i && b.tokens[i].output);
    }

    ids[0] = 25;
    assert(muse38g::prepare_verify_batch(&b, first + 5, ids[0], 16));
    assert(muse38g::bind_verify_batch(&b, ids, 16));
    assert(b.tokens.size() == 16);
    for (int i = 0; i < 16; ++i) {
        assert(b.tokens[i].id == ids[i] && b.tokens[i].pos[0] == first + 5 + i && b.tokens[i].output);
    }

    std::puts("38k-next verifier batch preparation preserves the anchor, positions and output flags");
}
