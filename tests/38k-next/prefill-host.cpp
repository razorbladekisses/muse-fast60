#include "muse-38kn-prefill.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <initializer_list>

namespace {
using namespace muse38kn::prefill;

constexpr uint32_t iq3s[] = {
#include "iq-table.inc"
};
constexpr uint32_t iq3xxs[] = {
#include "xx-table.inc"
};

static_assert(resident_512(256, 512, true, 2304));
static_assert(resident_512(1792, 512, true, 2304));
static_assert(!resident_512(1793, 512, true, 2304));
static_assert(!resident_512(0, 512, true, 2304));
static_assert(!resident_512(256, 511, true, 2304));
static_assert(!resident_512(256, 512, false, 2304));
static_assert(!resident_512(32257, 512, true, 65536));
static_assert(!resident_512(std::numeric_limits<int64_t>::max(), 512, true, 65536));
static_assert(resident_extent(256, 767, 768));
static_assert(resident_extent(2048, 2303, 65536));
static_assert(!resident_extent(256, 767, 0));
static_assert(!resident_extent(256, 768, 768));
static_assert(!resident_extent(1024, 767, 768));
static_assert(!resident_extent(256, 32768, 65536));
static_assert(!resident_extent(32769, 767, 65536));
static_assert(!resident_extent(256, UINT32_MAX, 65536));
static_assert(projection_width(256) && projection_width(512) && !projection_width(64));

bool check_words(const uint32_t * grid, size_t size, int shift, int sum_bound) {
    for (size_t i = 0; i < size; ++i) {
        int magnitude[4] = {};
        int sum = 0;
        for (int b = 0; b < 4; ++b) {
            const unsigned q = (grid[i] >> (8*b)) & 255u;
            if (shift && (q & 1u)) return false;
            magnitude[b] = int(q >> shift);
            sum += magnitude[b];
        }
        if (sum > sum_bound) return false;
        for (int sign = 0; sign < 16; ++sign) {
            int values[4] = {};
            uint32_t word = 0;
            for (int j = 0; j < 4; ++j) {
                values[j] = sign & (1 << j) ? -magnitude[j] : magnitude[j];
                word |= (uint32_t(values[j]) & 255u) << (8*j);
            }
            const uint32_t rotated = rotate_iq3_word(word);
            const auto recovered = hadamard4(vector4<int>{
                signed_byte(rotated, 0), signed_byte(rotated, 1),
                signed_byte(rotated, 2), signed_byte(rotated, 3),
            });
            if (recovered.x != 4*values[0] || recovered.y != 4*values[1] ||
                    recovered.z != 4*values[2] || recovered.w != 4*values[3]) return false;
        }
    }
    return true;
}
} // namespace

int main() {
    for (int n : {256, 512}) {
        bool seen[512] = {};
        for (int tile = 0; tile < n / tokens_128_tile; ++tile) {
            for (int warp = 0; warp < 4; ++warp) {
                for (int pair = 0; pair < 2; ++pair) {
                    for (int j = 0; j < 16; ++j) {
                        const int token = panel_tile(tile, warp)*64 + panel_pair(warp, pair)*16 + j;
                        if (token < 0 || token >= n || seen[token]) return 1;
                        seen[token] = true;
                    }
                }
            }
        }
        for (int token = 0; token < n; ++token) if (!seen[token]) return 1;
    }
    if (!check_words(iq3s, 512, 0, 42)) return 2;
    if (!check_words(iq3xxs, sizeof(iq3xxs)/sizeof(iq3xxs[0]), 1, 81)) return 3;
    std::puts("Prefill width, IMMA panel mapping and rotated IQ3 codebooks passed");
}
