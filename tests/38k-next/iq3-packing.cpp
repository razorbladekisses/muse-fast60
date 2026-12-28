#include "muse-38kn-iq3-pack.h"
#include "xx-pack.hpp"

#include <array>
#include <cstdio>
#include <cstring>
#include <utility>
#include <vector>

namespace {

template<int Code>
bool check_code(const muse_iq::IXX * weights, const uint32_t * packed, int block, int lane) {
    constexpr int blocks = 3;
    constexpr int group = Code / 2;
    constexpr int row_bank = Code % 2;
    const int row = lane / 4 + 8 * row_bank;
    const int sub = lane % 4;
    const auto & src = weights[row * blocks + block];
    uint32_t meta;
    std::memcpy(&meta, src.meta + 4 * group, sizeof(meta));
    const auto * g = src.lo + 8 * group + 2 * sub;
    const uint32_t expected = g[0] | (uint32_t(g[1]) << 8) | (((meta >> (7 * sub)) & 127u) << 16);
    const auto actual = muse38kn::iq3::code<Code>(packed + block * muse38kn::iq3::tile_words, lane);
    return expected == actual;
}

template<std::size_t... Codes>
bool check_codes(const muse_iq::IXX * weights, const uint32_t * packed, int block, int lane,
                 std::index_sequence<Codes...>) {
    return (check_code<Codes>(weights, packed, block, lane) && ...);
}

} // namespace

int main() {
    constexpr int k = 3 * 256;
    constexpr int m = 16;
    std::vector<muse_iq::IXX> blocks(k / 256 * m);
    uint32_t state = 0x218c5ae0u;
    for (auto & block : blocks) {
        block.d = 0x2800;
        auto * b = reinterpret_cast<uint8_t *>(&block);
        for (std::size_t j = sizeof(block.d); j < sizeof(block); ++j) {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            b[j] = uint8_t(state);
        }
    }

    std::vector<uint32_t> packed(muse38kn::iq3::tile_words * k / 256);
    muse_iq::packxx(blocks.data(), packed.data(), k, m);
    for (int block = 0; block < k / 256; ++block) {
        for (int lane = 0; lane < 32; ++lane) {
            if (!check_codes(blocks.data(), packed.data(), block, lane, std::make_index_sequence<16>{})) {
                std::fprintf(stderr, "packed grid mismatch at block %d lane %d\n", block, lane);
                return 1;
            }
        }
    }

    constexpr uint32_t positive[256] = {
#include "xx-table.inc"
    };
    constexpr auto grids = muse38kn::iq3::build_lut();
    for (uint32_t mask = 0; mask < 16; ++mask) {
        const uint32_t signs = ((mask * 0x00204081u) & 0x01010101u);
        for (int id = 0; id < 256; ++id) {
            const auto old = (positive[id] ^ (signs * 255u)) + signs;
            if (grids.values[mask][id] != old) {
                std::fprintf(stderr, "signed codebook mismatch at mask %u index %d\n", mask, id);
                return 2;
            }
        }
    }
    std::puts("IQ3_XXS packing and signed grids match the parent");
}
