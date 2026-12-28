#include "muse-38kn.h"
#include <cassert>
#include <cstdio>
#include <initializer_list>

int main() {
    using namespace muse38kn;
    assert(!parse_mask(nullptr, "fffffffff"));
    assert(!parse_mask("0", "fffffffff"));
    assert(!parse_mask("1", nullptr));
    assert(!parse_mask("1", "1234567890"));
    for (auto s : {"0xff", "-1", "garbage", "ff ", "f?f", "", " "}) {
        assert(!parse_mask("1", s));
    }
    assert(parse_mask("1", "FFFFFFFFF") == all_features);
    assert(!enabled(0) && !enabled(-1) && !enabled(37));
    assert(!enabled(63) && !enabled(99));
    for (int i = 1; i <= 36; ++i) {
        char s[16];
        const auto bit = UINT64_C(1) << (i - 1);
        std::snprintf(s, sizeof(s), "%09llx", static_cast<unsigned long long>(bit));
        assert(parse_mask("1", s) == bit);
        assert(enabled(i) == ((mask() & bit) != 0));
    }
    std::printf("38k-next controls validated %09llx\n", static_cast<unsigned long long>(mask()));
}
