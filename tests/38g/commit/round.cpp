// Exercise the actual DFlash2 tree planner, CUDA verifier, branch walk and
// sampler handoff together. The sampler double can force a token mid-path.
#include "muse-branch-pick.h"
#include "ggml-alloc.h"
#include "ggml-cuda.h"
#include <cassert>
#include <cstdio>
#include <numeric>

static constexpr int vocab_size = muse_verify::vocabulary;
static constexpr llama_token end_token = vocab_size - 1;
static constexpr llama_token forced_token = vocab_size - 2;
static const ggml_tensor * output;
struct llama_vocab {};
static llama_vocab vocab;
const llama_model * llama_get_model(const llama_context *) { return nullptr; }
const llama_vocab * llama_model_get_vocab(const llama_model *) { return &vocab; }
int32_t llama_vocab_n_tokens(const llama_vocab *) { return vocab_size; }
bool llama_vocab_is_eog(const llama_vocab *, llama_token t) { return t == 1; }

struct common_sampler {
    llama_tokens accepted;
    bool force = false;
    int direct = 0;
    int fallback = 0;
};
void common_sampler_free(common_sampler * s) { delete s; }
void common_sampler_accept(common_sampler * s, llama_token t, bool generated) {
    assert(generated);
    s->accepted.push_back(t);
}
bool common_sampler_muse_verify_greedy(const common_sampler *) { return true; }
bool common_sampler_muse_accept_gpu_commit(common_sampler * s, llama_context *, llama_token t) {
    if (s->force && s->direct == 1) return false;
    ++s->direct;
    common_sampler_accept(s, t, true);
    return true;
}
llama_tokens common_sampler_sample_and_accept_n_greedy(common_sampler * s, llama_context *,
                                                       const std::vector<int> & idx, const llama_tokens & draft) {
    assert(idx.size() == 1 && draft.empty());
    std::vector<float> row(vocab_size);
    const size_t bytes = sizeof(float)*row.size();
    ggml_backend_tensor_get(output, row.data(), bytes*idx.front(), bytes);
    const auto it = std::max_element(row.begin(), row.end());
    assert(*it == 2.f);
    ++s->fallback;
    const llama_token t = s->force ? forced_token : llama_token(it-row.begin());
    common_sampler_accept(s, t, true);
    return {t};
}
// Sampled requests must never reach the compact verifier.
bool common_sampler_muse_can_accept_gpu(common_sampler *, llama_context *, int, llama_token) { std::abort(); }
common_sampler * common_sampler_clone(common_sampler *) { std::abort(); }
llama_token common_sampler_sample(common_sampler *, llama_context *, int, bool) { std::abort(); }
llama_token_data_array * common_sampler_get_candidates(common_sampler *, bool) { std::abort(); }

int main() {
    auto * backend = ggml_backend_cuda_init(0);
    auto * reg = ggml_backend_reg_by_name("CUDA");
    assert(backend && reg);
    auto defer = reinterpret_cast<muse_verify::defer>(ggml_backend_reg_get_proc_address(reg,"muse_verify_defer_v1"));
    assert(defer);
    constexpr int stride = 16*17;
    std::vector<float> lattice(16*stride);
    for (int i = 1; i < 16; ++i) {
        auto * row = lattice.data()+i*stride;
        for (int j = 0; j < 16; ++j) {
            row[j] = float(i*16+j);
            for (int p = 0; p < 16; ++p) row[16+p*16+j] = -0.5f*j;
        }
    }
    muse_race random;
    random.reset(17, true);
    for (int width : {8, 16, 24, 32}) {
        muse_branch_plan plan;
        assert(plan.build(lattice.data(), stride, std::min(width,16), 256, 0.f, random, &vocab, 42, width));
        assert(plan.width == width);
        // Target a late sibling. Following linear row order would emit the wrong answer.
        std::vector<int> path;
        for (int j = width-1; j >= 0; j = plan.parent[j]) path.push_back(j);
        std::reverse(path.begin(), path.end());
        assert(path.size() >= 2);
        std::vector<int> indices(width);
        std::iota(indices.begin(), indices.end(), 0);
        auto * ctx = ggml_init({ggml_tensor_overhead()*3+ggml_graph_overhead_custom(4,false),nullptr,true});
        assert(ctx);
        auto * input = ggml_new_tensor_2d(ctx,GGML_TYPE_F32,vocab_size,width);
        auto * logits = ggml_scale(ctx,input,2.f);
        ggml_set_name(logits,"result_output");
        ggml_set_input(input);
        ggml_set_output(logits);
        output = logits;
        auto * graph = ggml_new_graph_custom(ctx,4,false);
        ggml_build_forward_expand(graph,logits);
        auto * buffer = ggml_backend_alloc_ctx_tensors(ctx,backend);
        assert(buffer);
        std::vector<float> scores(size_t(vocab_size)*width,-1.f);
        llama_tokens expected;
        for (size_t i = 0; i < path.size(); ++i) {
            const llama_token token = i+1 == path.size() ? end_token : plan.token[path[i+1]];
            scores[size_t(path[i])*vocab_size+token] = 1.f;
            expected.push_back(token);
        }
        // Ties on unrelated siblings are harmless. A root tie must force fallback.
        enum scenario { direct, forced, tie };
        for (auto mode : {direct, forced, tie}) {
            common_sampler_ptr owner(new common_sampler);
            owner->force = mode == forced;
            if (mode == tie) scores[1] = 1.f;
            ggml_backend_tensor_set(input,scores.data(),0,scores.size()*sizeof(float));
            {
                auto guard = plan.gpu_verify.arm(plan.race,width,plan.parent,plan.token,true);
                assert(guard.ticket != 0);
                assert(ggml_backend_graph_compute_async(backend,graph) == GGML_STATUS_SUCCESS);
                assert(defer(backend,logits));
            }
            const auto result = plan.verify(owner,nullptr,random,256,indices);
            assert(owner->accepted == result);
            if (mode == direct) {
                assert(result == expected && owner->direct == int(path.size()) && !owner->fallback);
            } else if (mode == forced) {
                assert(result == llama_tokens({expected.front(),forced_token}));
                assert(owner->direct == 1 && owner->fallback == 1);
            } else {
                assert(result == llama_tokens({1}) && !owner->direct && owner->fallback == 1);
            }
            for (size_t i = 0; i < result.size(); ++i) {
                assert(plan.path[i] == path[i] && plan.path_input[i] == plan.token[path[i]]);
            }
        }
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
    }
    ggml_backend_free(backend);
    std::puts("Tree-to-CUDA handoff, forced mid-path fallback and tied logits passed at 8/16/24/32 rows");
}
