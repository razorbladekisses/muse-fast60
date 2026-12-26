#include "muse-38h-edit.h"

#include <cassert>
#include <cstdio>
#include <vector>

int main(int argc, char ** argv) {
    using namespace muse38h_edit;
    if (argc > 1) {
        assert(enabled() == (argv[1][0] == '1'));
    }

    const std::vector<int32_t> original = {7, 8, 7, 9, 1, 3};
    assert(exact_prefix(original, original) == 6);
    assert(exact_prefix(original, std::vector<int32_t>{}) == 0);
    assert(exact_prefix(original, std::vector<int32_t>{7, 8, 7}) == 3);
    assert(exact_prefix(original, std::vector<int32_t>{7, 8, 0, 7, 9, 1, 3}) == 2);
    assert(exact_prefix(original, std::vector<int32_t>{7, 8, 9, 1, 3}) == 2);
    assert(exact_prefix(original, std::vector<int32_t>{7, 8, 7, 9, 1, 3, 4}) == 6);
    assert(!wants_anchor(8192, 4096, 512, 0, -1, 8192));
    assert(!wants_anchor(65536, 8192, 0, 0, -1, 8192));
    assert(!wants_anchor(65536, 65024, 512, 49152, -1, 8192));
    assert(wants_anchor(65536, 8192, 512, 0, -1, 8192));
    assert(!wants_anchor(65536, 8192, 512, 0, -1, 16384));
    // The user-turn anchor needs an existing batch with sufficient separation.
    assert(wants_anchor(262144, 23808, 512, 0, 23999, 8192));
    assert(!wants_anchor(262144, 23808, 512, 20480, 23999, 8192));
    assert(!wants_anchor(262144, 23808, 512, 0, 24320, 8192));

    for (int64_t total : {int64_t(16384), int64_t(262144), int64_t(1048576)}) {
        std::vector<int64_t> anchors;
        int64_t last = 0;
        for (int64_t pos = 0; pos + 512 <= total; pos += 512) {
            if (wants_anchor(total, pos, 512, last, -1, 8192)) {
                assert(pos > last);
                anchors.push_back(pos);
                last = pos;
            }
        }
        assert(!anchors.empty());
        assert(anchors.size() < target_anchors);
        if (total == 262144) {
            // An edit in the middle of the document can roll back to an
            // existing window close to the edit, instead of to the start.
            const int64_t mismatch = 153000;
            const auto choice = std::find_if(anchors.rbegin(), anchors.rend(), [&](int64_t n) {
                return reusable(n, n - 2048, n - 1, mismatch, 2048);
            });
            assert(choice != anchors.rend());
            assert(*choice == 131072);
            assert(mismatch - (*choice - 1) < total / target_anchors);
        }
    }

    assert(reusable(131072, 129024, 131071, 131072, 2048));
    assert(!reusable(131072, 129024, 131071, 131071, 2048));
    assert(!reusable(131072, 129025, 131071, 131072, 2048));
    assert(!reusable(131072, 129024, 131072, 131072, 2048));
    assert(!reusable(131072, 129024, 131071, 131072, 0));
    assert(!reusable(131072, -1, 131071, 131072, 2048));
    assert(reusable(512, 0, 511, 153600, 2048));
    assert(!reusable(512, 1, 511, 153600, 2048));
    std::puts("38h edit policy passed");
}

