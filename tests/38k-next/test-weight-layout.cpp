#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#include "muse-38kn-weight-layout.h"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace layout = muse38kn_weight;

static void require(bool value, const char * what) {
    if (!value) {
        std::cerr << what << "\n";
        std::exit(1);
    }
}

template<typename Block, int BlocksPerUnit = 1>
static void test_type(int rows, int units) {
    constexpr int bytes = sizeof(Block)*BlocksPerUnit;
    constexpr int group = layout::grouped_units(bytes)*BlocksPerUnit;
    const auto map = layout::make(rows, units, bytes);
    require(map.valid(), "fixture has invalid shape");
    std::vector<uint8_t> canonical(map.bytes()), packed(map.bytes());
    uint32_t rng = 0x941ab539u;
    for (auto & value : canonical) {
        rng = rng*1664525u + 1013904223u;
        value = uint8_t(rng >> 24);
    }

    require(layout::pack(map, canonical.data(), packed.data(), packed.size()), "pack failed");
    std::vector<uint8_t> restored(packed.size());
    require(layout::unpack_host(map, packed.data(), restored.data(), restored.size()), "host unpack failed");
    require(restored == canonical, "host unpack changed quant block");
    require(!layout::pack(map, canonical.data(), canonical.data(), canonical.size()), "accepted in-place pack");
    require(!layout::pack(map, canonical.data(), packed.data(), packed.size() - 1), "accepted short destination");

    const int blocks = units*BlocksPerUnit;
    for (int row = 0; row < rows; ++row) {
        for (int block = 0; block < blocks; ++block) {
            const size_t source = (size_t(row)*blocks + block)*sizeof(Block);
            const size_t dest = layout::packed_block_index<group>(block, row, blocks)*sizeof(Block);
            require(dest == map.packed_unit(row, block/BlocksPerUnit) + (block%BlocksPerUnit)*sizeof(Block), "kernel and uploader disagree");
            require(std::equal(canonical.begin() + source, canonical.begin() + source + sizeof(Block),
                               packed.begin() + dest), "quant block changed");
            // The production MMQ loader receives a base pointer at an aligned output tile.
            const int tile = (row/16)*16;
            const size_t local = size_t(tile)*blocks*sizeof(Block) +
                layout::packed_block_index<group>(block, row-tile, blocks)*sizeof(Block);
            require(local == dest, "tile-local and whole-matrix addresses differ");
        }
    }
}

int main() {
    require(!layout::make(17, 16, 110).valid(), "accepted incomplete output tile");
    require(!layout::make(32, 17, 110).valid(), "accepted incomplete K group");
    require(!layout::make(32, 16, 257).valid(), "accepted invalid block size");
    require(!layout::make(-32, 16, 110).valid(), "accepted negative output extent");
    require(!layout::make(32, 16, 0).valid(), "accepted zero-size block");

    for (int units : {16, 26, 78}) {
        test_type<block_q2_0, 4>(128, units);
        test_type<block_q2_K>(128, units);
        test_type<block_q3_K>(128, units);
        test_type<block_iq1_s>(128, units);
        test_type<block_iq1_m>(128, units);
        test_type<block_iq2_xxs>(128, units);
        test_type<block_iq2_xs>(128, units);
        test_type<block_iq4_xs>(128, units);
    }
    for (unsigned index = 0; index < 128; ++index) {
        require(layout::sign_mask(uint8_t(index)) == ksigns64[index], "signed-grid table differs from compact signs");
    }
    std::cout << "Same-size packing and all 128 codebook sign masks passed\n";
}
