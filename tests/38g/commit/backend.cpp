#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "server.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace muse_verify;
static void check(bool ok, const char * message) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}

int main() {
    auto * backend = ggml_backend_cuda_init(0);
    check(backend != nullptr, "CUDA0 backend initialization failed");
    auto * ctx = ggml_init({ggml_tensor_overhead()*3+ggml_graph_overhead_custom(4,false),nullptr,true});
    check(ctx != nullptr,"context initialization failed");
    auto * input = ggml_new_tensor_2d(ctx,GGML_TYPE_F32,vocabulary,max_rows);
    auto * logits = ggml_scale(ctx,input,2.0f);
    ggml_set_name(logits,"result_output");
    ggml_set_input(input);
    ggml_set_output(logits);
    auto * graph = ggml_new_graph_custom(ctx,4,false);
    ggml_build_forward_expand(graph,logits);
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx,backend);
    check(buffer != nullptr,"tensor allocation failed");
    std::vector<float> scores(size_t(vocabulary)*max_rows,-2.0f);
    scores[114]=1.0f;
    scores[size_t(vocabulary)*14+131]=1.0f;
    scores[size_t(vocabulary)*31+55]=1.0f;
    ggml_backend_tensor_set(input,scores.data(),0,scores.size()*sizeof(float));

    auto * reg = ggml_backend_reg_by_name("CUDA");
    check(reg != nullptr,"CUDA register unavailable");
    const auto defer_output = reinterpret_cast<defer>(ggml_backend_reg_get_proc_address(reg,"muse_verify_defer_v1"));
    check(defer_output != nullptr,"compact verifier unavailable");

    int parents[max_rows];
    int32_t tokens[max_rows];
    for (int i=0; i<max_rows; ++i) {
        parents[i]=0;
        tokens[i]=100+i;
    }
    parents[0]=-1;
    parents[31]=14;

    request round;
    {
        auto guard=round.arm(false,max_rows,parents,tokens,true);
        check(guard.ticket!=0,"compact request not armed");
        check(ggml_backend_graph_compute_async(backend,graph)==GGML_STATUS_SUCCESS,"graph submission failed");
        check(!defer_output(backend,input),"request accepted wrong tensor name");
        check(defer_output(backend,logits),"greedy graph output was not deferred");
    }
    answer result{};
    check(round.read(result) && validate(round.plan,result),"invalid device result");
    check(result.deferred && result.size==3 && result.row[1]==14 && result.row[2]==31 &&
            result.input[1]==114 && result.input[2]==131 && result.next_token==55,"invalid compact path");
    check(!round.read(result),"old ticket remained readable");
    std::vector<float> fallback(vocabulary);
    ggml_backend_tensor_get_async(backend,logits,fallback.data(),size_t(vocabulary)*sizeof(float)*14,
            fallback.size()*sizeof(float));
    ggml_backend_synchronize(backend);
    check(fallback[131]==2.0f && fallback[55]==-4.0f,"deferred raw tensor was not available");
    {
        auto guard=round.arm(true,max_rows,parents,tokens,true);
        check(guard.ticket==0,"sampled verifier armed the greedy result");
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
    std::puts("CUDA backend compact graph handoff checks passed");
}
