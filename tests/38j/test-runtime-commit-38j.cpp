// Exercise the runtime ABI with the 13+39-layer cache layout and full logit
// width. Synthetic source rows are checked byte-for-byte after the receipt.
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml-cuda/muse-next/verify/server.h"
#include "ggml-muse-38j.h"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
template<class F> F lookup(const char * name) {
    auto fn = ggml_backend_reg_get_proc_address(ggml_backend_cuda_reg(), name);
    if (!fn) std::fprintf(stderr, "Missing procedure %s\n", name);
    assert(fn);
    return reinterpret_cast<F>(fn);
}

using provider = ggml_backend_buffer_type_t (*)(ggml_backend_buffer_type_t);
constexpr int changed_rows = 32;
constexpr int storage[2] = {4096, 128};
constexpr int width_kv = 256;
struct kv_store {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t memory = nullptr;
    std::vector<ggml_tensor *> tensors;
    std::vector<std::vector<uint8_t>> rows;
    int start;
    kv_store(int cache, bool mapped) : start(storage[cache] - changed_rows) {
        ctx = ggml_init({1u<<20, nullptr, true});
        assert(ctx);
        auto type = ggml_backend_cuda_buffer_type(0);
        if (mapped) type = lookup<provider>("muse_host_kv_type_v1")(type);
        assert(type);
        const int n = cache == 0 ? 26 : 78;
        for (int i = 0; i < n; ++i) {
            auto * t = ggml_new_tensor_2d(ctx, cache ? GGML_TYPE_Q8_0 : GGML_TYPE_Q4_0, width_kv, storage[cache]);
            ggml_format_name(t, "cache_%c_l%d", i%2 ? 'v' : 'k', i/2);
            tensors.push_back(t);
            auto & bytes = rows.emplace_back(t->nb[1]*changed_rows);
            for (size_t j = 0; j < bytes.size(); ++j) {
                bytes[j] = uint8_t(i*113 + (j/t->nb[1])*5 + (j%t->nb[1])*7);
            }
        }
        memory = ggml_backend_alloc_ctx_tensors_from_buft(ctx, type);
        assert(memory && ggml_backend_buffer_get_type(memory) == type);
        if (mapped) assert(ggml_backend_buffer_get_size(memory) >= (8u<<20));
    }
    void prepare(muse_verify::commit_cache & slot, int width, bool invalidate) {
        slot.mapped_invalidation = invalidate;
        slot.count = tensors.size();
        for (int r=0; r<width; ++r) slot.slots[r] = start + ((5*r + 3) % changed_rows);
        for (size_t k=0; k<tensors.size(); ++k) {
            auto * tensor = tensors[k];
            slot.tensors[k] = tensor;
            ggml_backend_tensor_set(tensor, rows[k].data(), start*tensor->nb[1], rows[k].size());
        }
    }
    void compare(const muse_verify::commit_cache & slot, const muse_verify::answer & ans, bool changed) const {
        for (size_t k=0; k<tensors.size(); ++k) {
            auto * tensor = tensors[k];
            const size_t pitch = tensor->nb[1];
            std::vector<uint8_t> given(rows[k].size());
            ggml_backend_tensor_get(tensor, given.data(), start*pitch, given.size());
            auto expected = rows[k];
            if (changed) {
                for (int i=0; i<ans.size; ++i) {
                    std::memcpy(expected.data() + (slot.slots[i] - start)*pitch,
                                rows[k].data() + (slot.slots[ans.row[i]] - start)*pitch, pitch);
                }
            }
            assert(given == expected);
        }
    }
    ~kv_store() {
        ggml_backend_buffer_free(memory);
        ggml_free(ctx);
    }
};


// Feed a real graph-built topology through the same request guard as the server.
// The target deliberately follows the path to the last leaf to exercise the
// physical row map, including branches outside the primary draft.
void chained(ggml_backend_t cuda, int width, kv_store & base, kv_store & swa, ggml_tensor * logits) {
    using namespace muse_verify;
    constexpr int stride = 6656;
    constexpr int rows = 16;
    std::vector<float> lattice(rows*stride);
    for (int d=1; d<rows; ++d) {
        float * row = lattice.data() + d*stride;
        for (int j=0; j<16; ++j) {
            row[j] = float(500+d*16+j);
            for (int p=0;p<16;++p) row[16+p*16+j] = j == p ? 0.f : -1.25f - .19f*j;
        }
    }
    ggml_muse_38j_tree_request build{};
    build.host_lattice = lattice.data();
    build.row_stride = stride;
    build.lattice_rows = rows;
    build.rows = width;
    build.leaf_cap = width/2;
    build.anchor = 420;
    build.vocabulary = vocabulary;
    ggml_muse_38j_tree_result device_tree{};
    assert(lookup<ggml_muse_38j_tree_build_fn>("muse_38j_tree_build_v1")(&build, &device_tree));
    assert(device_tree.rows == width && device_tree.leaves > 1);
    std::vector<int> route;
    for (int row=width-1;row>=0;row=device_tree.parent[row]) {
        assert(row < width && device_tree.parent[row] < row);
        route.push_back(row);
    }
    std::reverse(route.begin(), route.end());
    assert(route[0] == 0 && route.size() < size_t(width));
    constexpr int bonus = 1712;
    std::vector<float> values(size_t(vocabulary)*width, -50.f);
    for (int i=0;i<width;++i) {
        float * row = values.data() + size_t(i)*vocabulary;
        row[bonus] = 10.f; row[201946] = 9.f; row[4996] = 8.f; row[88] = 7.f;
    }
    for (size_t i=1;i<route.size();++i) {
        float * row = values.data() + size_t(route[i-1])*vocabulary;
        row[device_tree.token[route[i]]] = 11.f;
    }
    ggml_backend_tensor_set(logits, values.data(), 0, ggml_nbytes(logits));
    commit_input args{};
    args.width = width;
    args.vocab = &build;
    args.is_terminal = [](const void *, int32_t) { return false; };
    base.prepare(args.cache[0], width, true);
    swa.prepare(args.cache[1], width, false);
    request verifier;
    answer result{};
    const bool shadow = muse38g::flag_one("MUSE_38J_VALIDATE");
    {
        auto guard = verifier.arm(false, width, device_tree.parent, device_tree.token, true, true, true, true);
        assert(guard.ticket && verifier.plan.compact && verifier.plan.device_commit && verifier.plan.recycle);
        assert(verifier.plan.shadow_commit == shadow);
        assert(lookup<defer_commit>("muse_verify_defer_commit_v1")(cuda, logits, &args));
    }
    assert(verifier.read(result) && validate(verifier.plan, result));
    assert(result.size == int(route.size()) && result.next_token == bonus);
    assert(result.shadow_commit == shadow && result.committed == !shadow);
    for (int i=0;i<result.size;++i) {
        const int expected = i+1 < result.size ? device_tree.token[route[i+1]] : bonus;
        assert(result.row[i] == route[i] && result.input[i] == device_tree.token[route[i]]);
        assert(result.token[i] == expected && result.alternatives[route[i]].count == 4);
        assert(result.alternatives[route[i]].data[0].id == expected);
    }
    assert(!verifier.read(result));
    base.compare(args.cache[0], result, !shadow);
    swa.compare(args.cache[1], result, !shadow);
    std::printf("38j tree to server receipt checked rows=%d shadow=%d\n", width, int(shadow));
}

void exercise(ggml_backend_t cuda, int width, bool mapped) {
    using namespace muse_verify;
    auto start = lookup<begin>("muse_verify_begin");
    auto finish = lookup<end>("muse_verify_end");
    auto submit = lookup<defer_commit>("muse_verify_defer_commit_v1");
    auto wanted = lookup<wants_commit>("muse_verify_wants_commit_v1");
    auto receipt = lookup<get>("muse_verify_get");
    auto * ctx = ggml_init({1u<<20, nullptr, true});
    assert(ctx);
    auto * logits = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, vocabulary, width);
    ggml_set_name(logits, "result_output");
    ggml_set_output(logits);
    auto * memory = ggml_backend_alloc_ctx_tensors(ctx, cuda);
    assert(memory);
    kv_store base(0, mapped), swa(1, false);
    tree plan{};
    plan.size = width;
    plan.compact = plan.device_commit = plan.recycle = true;
    for (int i=0;i<width;++i) {
        plan.parent[i] = i == 0 ? -1 : (i-1)/2;
        plan.token[i] = 201000 + i;
    }
    std::vector<float> values(size_t(vocabulary)*width, -50.f);
    std::vector<int> chosen;
    for (int i=0; i<width; ++i) {
        const int child = i*2 + 2;
        const int best = child < width ? plan.token[child] : 30;
        chosen.push_back(best);
        auto * row = values.data() + i*vocabulary;
        row[best] = 10.f; row[10003] = 9.f; row[40011] = 8.f; row[7] = 7.f;
    }
    ggml_backend_tensor_set(logits, values.data(), 0, ggml_nbytes(logits));
    enum mode { live, shadow, missing_invalidation, invalid_slot, terminal, suppressed, tied };
    for (auto test : {live, shadow, missing_invalidation, invalid_slot, terminal, suppressed, tied}) {
        if (!mapped && test == missing_invalidation) continue;
        plan.shadow_commit = test == shadow;
        int32_t terminal_token = test == terminal ? plan.token[2] : -1;
        commit_input args{};
        args.width = width;
        args.vocab = &terminal_token;
        args.is_terminal = [](const void * p, int32_t token) { return token == *static_cast<const int32_t *>(p); };
        base.prepare(args.cache[0], width, test != missing_invalidation);
        swa.prepare(args.cache[1], width, false);
        if (test == invalid_slot) args.cache[1].slots[1] = storage[1];
        if (test == suppressed) {
            args.n_suppressed = 1;
            args.suppressed = &chosen[0];
        }
        if (test == tied) {
            const float tie = 10.f;
            ggml_backend_tensor_set(logits, &tie, sizeof(float)*123, sizeof(float));
        }
        assert(!wanted());
        const uint64_t id = start(&plan);
        assert(id && wanted() && !start(&plan));
        answer ans{};
        assert(!receipt(id, &ans));
        assert(submit(cuda, logits, &args));
        finish(id);
        assert(!wanted() && !receipt(id+1, &ans));
        assert(receipt(id, &ans));
        const bool reject = test == tied || test == suppressed;
        assert(validate(plan, ans) == !reject);
        assert(ans.committed == (test == live));
        assert(ans.shadow_commit == (test == shadow));
        if (!reject) {
            assert(ans.size == (width == 8 ? 3 : 4) && ans.next_token == 30);
            for (int r=0; r<width; ++r) {
                auto & top = ans.alternatives[r];
                assert(top.count == 4);
                assert(top.data[0].id == chosen[r] && top.data[1].id == 10003 &&
                       top.data[2].id == 40011 && top.data[3].id == 7);
                for (int k=0;k<4;++k) assert(top.data[k].logit == 10.f - k);
            }
        }
        base.compare(args.cache[0], ans, test == live);
        swa.compare(args.cache[1], ans, test == live);
    }
    if (mapped) chained(cuda, width, base, swa, logits);
    ggml_backend_buffer_free(memory);
    ggml_free(ctx);
}
}

int main() {
    auto * gpu = ggml_backend_cuda_init(0);
    assert(gpu);
    for (int width : {8,16}) {
        exercise(gpu, width, false);
        exercise(gpu, width, true);
    }
    ggml_backend_free(gpu);
    std::puts("38j registry validated 104 KV tensors, mapped and resident commits, top4 and shadow/fallback safety");
}
