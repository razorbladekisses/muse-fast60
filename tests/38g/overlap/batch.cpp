#include "muse-38g-overlap-batch.h"

#include <array>
#include <cassert>
#include <iostream>
#include <limits>
#include <vector>

struct fixture_batch {
    struct token {
        int32_t id = -1;
        std::array<int32_t, 4> pos{};
        int32_t seq_id = -1;
        bool output = false;
    };

    std::vector<token> tokens;
    size_t n_tokens_max = 32;
    int32_t n_vocab = 202048;
    int32_t n_seq_max = 1;
    int32_t n_adds = 0;

    int32_t add_token(int32_t seq) {
        const int32_t i = static_cast<int32_t>(tokens.size());
        tokens.emplace_back().seq_id = seq;
        ++n_adds;
        return i;
    }
};

int main() {
    fixture_batch batch;
    std::array<int32_t, 32> ids;
    for (int i = 0; i < static_cast<int>(ids.size()); ++i) {
        ids[i] = 100 + i*3;
    }
    const std::array<int32_t, 6> widths = {32, 8, 16, 24, 32, 32};
    int32_t first = 1040200;
    for (int32_t width : widths) {
        assert(muse38g::prepare_verify_batch(&batch, first, ids[0], width));
        const auto previous_adds = batch.n_adds;
        assert(muse38g::bind_verify_batch(&batch, ids.data(), width));
        assert(batch.n_adds == previous_adds);
        for (int32_t i = 0; i < width; ++i) {
            assert(batch.tokens[i].id == ids[i]);
            assert(batch.tokens[i].pos[0] == first + i);
            assert(batch.tokens[i].seq_id == 0);
            assert(batch.tokens[i].output);
        }
        assert(muse38g::prepare_verify_batch(&batch, first + 1, ids[0], width));
        assert(batch.n_adds == previous_adds);
        ++first;
    }

    assert(muse38g::bind_verify_batch(&batch, ids.data(), 8));
    assert(batch.tokens.size() == 8);
    assert(!muse38g::bind_verify_batch(&batch, ids.data(), 9));
    ids[1] = -1;
    ids[0] = 999;
    assert(!muse38g::bind_verify_batch(&batch, ids.data(), 8));
    assert(batch.tokens[0].id == 100);
    assert(!muse38g::prepare_verify_batch(&batch, -1, 1, 8));
    assert(!muse38g::prepare_verify_batch(&batch, std::numeric_limits<int32_t>::max(), 1, 8));
    assert(!muse38g::prepare_verify_batch(&batch, first, 1, 33));
    assert(!muse38g::prepare_verify_batch(&batch, first, batch.n_vocab, 8));
    batch.n_seq_max = 2;
    assert(!muse38g::prepare_verify_batch(&batch, first, 1, 8));
    std::cout << "overlap verify-batch correctness checks passed\n";
}
