#include "muse-38f-plan.h"
#include "muse-38g-prefill.h"

#include <cstring>

using muse38g::resident_prefill_256;
static_assert(!resident_prefill_256(255, 512, true));
static_assert(resident_prefill_256(256, 512, true));
static_assert(resident_prefill_256(65280, 256, true));
static_assert(!resident_prefill_256(65281, 256, true));
static_assert(resident_prefill_256(65024, 512, true));
static_assert(!resident_prefill_256(65025, 512, true));
static_assert(!resident_prefill_256(256, 512, false));
static_assert(!resident_prefill_256(256, 128, true));
static_assert(!resident_prefill_256(-1, 256, true));

using muse38g::mapped_prefill_256;
static_assert(!mapped_prefill_256(65535, 512, true));
static_assert(mapped_prefill_256(65536, 512, true));
static_assert(mapped_prefill_256(261888, 256, true));
static_assert(!mapped_prefill_256(261889, 256, true));
static_assert(mapped_prefill_256(261632, 512, true));
static_assert(!mapped_prefill_256(261633, 512, true));
static_assert(!mapped_prefill_256(65536, 512, false));
static_assert(!mapped_prefill_256(65536, 511, true));

int main(int argc, const char ** argv) {
    if (argc != 2) return 1;
    const bool wide = std::strcmp(argv[1], "on") == 0;
    const bool hybrid = std::strcmp(argv[1], "hybrid") == 0;
    if (muse_gsq_fastpp() != hybrid || muse_prefill_limit() != (hybrid ? 256 : 64)) return 3;
    for (int width = 1; width <= 513; ++width) {
        const bool prefill = !hybrid && (width == 64 || width == 128 || (width == 256 && wide));
        if (muse_38f::prefill_width(width) != prefill ||
            muse_38f::projection_width(width) != (prefill || (width >= 2 && width <= 16))) return 2;
    }
    return 0;
}
