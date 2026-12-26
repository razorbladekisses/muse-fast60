#include "muse-38f-plan.h"
#include <cassert>
#include <cstring>

int main(int argc, char ** argv) {
    using namespace muse_38f;
    assert(argc == 2);
    assert(enabled() == (std::strcmp(argv[1], "on") == 0));
    for (int n = 0; n <= 256; ++n) {
        const bool decode = n >= 2 && n <= 16;
        const bool prompt = n == 64 || n == 128;
        assert(prefill_width(n) == prompt);
        assert(projection_width(n) == (decode || prompt));
        assert(verify_shape(6656, 19968, n) == decode);
        assert(verify_shape(19968, 6656, n) == decode);
        assert(verify_shape(6656, 4096, n) == decode);
        assert(verify_shape(4096, 6656, n) == decode);
        assert(prefill_shape(6656, 19968, n) == prompt);
        assert(prefill_shape(19968, 6656, n) == prompt);
        assert(prefill_shape(6656, 4096, n) == prompt);
        assert(prefill_shape(4096, 6656, n) == prompt);
        assert(!verify_shape(6656, 202048, n));
        assert(!verify_shape(6656, 1024, n));
        assert(!prefill_shape(33280, 6656, n));
        assert(!prefill_shape(4096, 4096, n));
    }
    for (int i = -1; i <= 10; ++i) {
        assert(packed_kind(i) == (i == 3 || i == 5 || i == 7));
    }
}
