#include "muse-branch-map.h"
#include "muse-branch-pick.h"

#include <cassert>
#include <cstdlib>
#include <cstring>
#include <vector>

// The planner only needs the public vocabulary size and EOS query.
void ggml_abort(const char *, int, const char *, ...) { std::abort(); }
struct llama_vocab {};
int32_t llama_vocab_n_tokens(const llama_vocab *) { return 1024; }
bool llama_vocab_is_eog(const llama_vocab *, llama_token token) { return token == 1; }

bool ggml_backend_buffer_is_host(ggml_backend_buffer_t) { return true; }
bool ggml_is_contiguous(const ggml_tensor *) { return true; }
int64_t ggml_nelements(const ggml_tensor * t) { return t->ne[0]; }
void ggml_backend_tensor_set(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    std::memcpy(static_cast<char *>(t->data) + offset, data, size);
}

static void env(const char * name, const char * value) {
    assert(_putenv_s(name, value) == 0);
}

static void topology(const muse_branch_plan & plan, int expected_rows, int lattice_rows) {
    assert(plan.width == expected_rows && plan.lattice_width == lattice_rows);
    assert(plan.parent[0] == -1 && plan.depth[0] == 0);
    assert(plan.leaves >= 1 && plan.leaves <= plan.width/2);
    assert(plan.deepest < lattice_rows);
    for (int i = 1; i < plan.width; ++i) {
        assert(plan.parent[i] >= 0 && plan.parent[i] < i);
        assert(plan.depth[i] == plan.depth[plan.parent[i]] + 1);
        assert(plan.depth[i] < lattice_rows);
        assert(plan.token[i] != 1);
    }
}

static void verify_masks(muse_branch_map & map) {
    constexpr int keys = 64;
    constexpr int capacity = muse_branch_map::max_rows;
    llama_pos linear_pos[capacity]{};
    llama_pos output_pos[capacity]{};
    int64_t temporary[capacity]{};
    llama_ubatch batch{};
    batch.n_tokens = map.width;
    batch.n_seqs_unq = 1;
    batch.pos = linear_pos;
    for (int i = 0; i < map.width; ++i) {
        linear_pos[i] = map.position[0] + i;
        temporary[i] = (61 + i*3) % keys; // Nonconsecutive and wraps.
    }
    ggml_tensor positions{};
    positions.type = GGML_TYPE_I32;
    positions.ne[0] = map.width;
    positions.data = output_pos;
    map.set_positions(&batch, &positions, 1);
    ggml_tensor indices{};
    indices.type = GGML_TYPE_I64;
    indices.ne[0] = map.width;
    indices.data = temporary;
    std::vector<ggml_fp16_t> values(keys*map.width), original(values.size());
    ggml_tensor mask{};
    mask.type = GGML_TYPE_F16;
    mask.ne[0] = keys;
    mask.ne[1] = map.width;
    mask.ne[2] = mask.ne[3] = 1;
    mask.data = values.data();
    for (int window = 0; window < 2; ++window) {
        for (int q = 0; q < map.width; ++q) {
            for (int k = 0; k < keys; ++k) {
                values[q*keys+k] = original[q*keys+k] = window && k < q ? 0xfc00u : 0;
            }
        }
        map.set_mask(&batch, window, &indices, &mask);
        for (int q = 0; q < map.width; ++q) {
            assert(output_pos[q] == map.position[q]);
            for (int k = 0; k < keys; ++k) {
                auto expected = original[map.depth[q]*keys+k];
                for (int j = 0; j < map.width; ++j) {
                    if (temporary[j] == k) expected = 0xfc00u;
                }
                for (int j = q; j >= 0; j = map.parent[j]) {
                    if (temporary[j] == k) expected = 0;
                }
                assert(values[q*keys+k] == expected);
            }
        }
    }
    assert(map.ready == 7);
}

int main() {
    env("MUSE_38G", "1");
    env("MUSE_38F_GSQ", "1");
    env("MUSE_38C_FASTPP", "");
    env("MUSE_38E_TREE", "");
    llama_vocab vocab;
    constexpr int stride = 272;
    constexpr int lattice_rows = 16;
    std::vector<float> lattice(lattice_rows*stride);
    for (int i = 1; i < lattice_rows; ++i) {
        auto * row = lattice.data() + i*stride;
        for (int j = 0; j < 16; ++j) row[j] = float(i*16+j);
        for (int parent = 0; parent < 16; ++parent) {
            for (int j = 0; j < 16; ++j) row[16+parent*16+j] = -0.5f*j;
        }
    }
    muse_race rng;
    rng.reset(17, true);
    for (float temperature : {0.0f, 0.7f}) {
        for (int rows : {8, 16, 24, 32}) {
            const int n = std::min(rows, lattice_rows);
            env("MUSE_38G_TREE", rows > 16 ? "1" : "0");
            env("MUSE_38G_TREE_ROWS", rows == 32 ? "32" : "24");
            muse_branch_plan plan;
            assert(plan.requested_rows(n) == rows);
            assert(plan.build(lattice.data(), stride, n, 256, temperature, rng, &vocab, 42, rows));
            topology(plan, rows, n);

            // RoPE uses depth, while the KV allocator retains physical row positions.
            muse_branch_map map;
            int non_null_owner;
            map.begin(reinterpret_cast<const llama_context *>(&non_null_owner), plan.parent, rows, 2047);
            for (int i = 0; i < rows; ++i) {
                assert(map.position[i] == 2047 + plan.depth[i]);
            }
            verify_masks(map);
        }
    }
    env("MUSE_38G_TREE", "1");
    env("MUSE_38G_TREE_ROWS", "31");
    assert(muse_branch_plan::requested_rows(16) == 16);
    env("MUSE_38G_TREE_ROWS", "32");
    muse_branch_plan plan;
    assert(plan.build(lattice.data(), stride, 16, 256, 0.f, rng, &vocab, 42, 24));
    topology(plan, 24, 16);
    // Without capacity for wider verification, keep the baseline shape.
    assert(plan.build(lattice.data(), stride, 16, 256, 0.f, rng, &vocab, 42));
    topology(plan, 16, 16);
    // A lattice with a single option per position cannot produce 32 valid nodes.
    for (int i = 1; i < lattice_rows; ++i) {
        auto * row = lattice.data() + i*stride;
        for (int j = 1; j < 16; ++j) row[j] = 1;
    }
    assert(plan.build(lattice.data(), stride, 16, 256, 0.f, rng, &vocab, 42, 32));
    topology(plan, 16, 16);
    lattice[lattice_rows*stride-stride] = -1;
    assert(!plan.build(lattice.data(), stride, 16, 256, 0.f, rng, &vocab, 42, 32));
    assert(!plan);
}
