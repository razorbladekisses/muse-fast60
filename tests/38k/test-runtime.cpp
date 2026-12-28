// A real ggml CUDA graph with generated Q4_0 KV. No model, prompt or performance harness.
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "muse-38i-mask.h"
#include "muse-38k-io.h"
#include "ggml-cuda/muse-38k-policy.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>

namespace {
constexpr int dim = 128, heads = 32, groups = 2, width = 256;
constexpr int pitch = 144;
const int n = std::getenv("MUSE_QA_LONG_KV") ? 1048576 : 262144 + width;
constexpr int needle = 100;
constexpr float scale = 0.08838834764831845f;
using mapped_fn = ggml_backend_buffer_type_t (*)(ggml_backend_buffer_type_t);
using dirty_fn = void (*)(const void *, int, int, const void *);
using phase_fn = void (*)(uint64_t, int64_t, int64_t, int32_t);

template<class F> F lookup(const char * name) {
    auto * proc = ggml_backend_reg_get_proc_address(ggml_backend_cuda_reg(), name);
    assert(proc);
    return reinterpret_cast<F>(proc);
}

void round_trip(ggml_tensor * tensor, bool enabled) {
    const size_t off = 511*pitch, bytes = 17*pitch;
    auto * ptr = muse38k_io::mapped(tensor, off, bytes, false);
    assert(bool(ptr) == enabled);
    assert(!muse38k_io::mapped(tensor, off+1, bytes, false));
    assert(!muse38k_io::mapped(tensor, off, bytes-1, true));
    assert(!muse38k_io::mapped(tensor, ggml_nbytes(tensor), bytes, false));
    assert(!muse38k_io::mapped(tensor, size_t(-1), bytes, false));
    assert(!muse38k_io::mapped(tensor, 0, size_t(-1), true));
    if (!enabled) return;
    std::vector<uint8_t> expected(bytes+2*pitch), actual(expected.size());
    ggml_backend_tensor_get(tensor, expected.data(), off-pitch, expected.size());
    assert(!std::memcmp(expected.data()+pitch, ptr, bytes));
    FILE * f = std::fopen("mapped.bin","w+bx");
    assert(f && std::fwrite(ptr,1,bytes,f) == bytes);
    std::rewind(f);
    ggml_backend_tensor_memset(tensor, 0, off, bytes);
    auto * dst = muse38k_io::mapped(tensor, off, bytes, true);
    assert(dst == ptr && std::fread(dst,1,bytes,f) == bytes);
    std::fclose(f);
    assert(!std::remove("mapped.bin"));
    ggml_backend_tensor_get(tensor, actual.data(), off-pitch, actual.size());
    assert(expected == actual);
}

void fill(ggml_tensor * t, bool keys, int page) {
    // Most pages have a loose bound (6+6) but no single row above 6.
    // The evidence page has a weaker bound (4+4) and stronger midpoint.
    std::vector<uint8_t> data(ggml_nbytes(t), 0x88);
    for (int r = 0; r < n; ++r) {
        const bool evidence = r/width == page;
        for (int h = 0; h < groups; ++h) {
            auto * head = data.data() + r*pitch + h*pitch/groups;
            for (int i = 0; i < pitch/groups; i += 18) {
                head[i] = 0; head[i+1] = 0x3c;
                if (!keys && evidence) std::fill_n(head+i+2,16,uint8_t(h ? 0x55 : 0xcc));
            }
            if (keys) {
                head[2] = uint8_t(evidence ? 0x8c : (r%2 ? 0x8e : 0x88));
                head[3] = uint8_t(evidence ? 0x8c : (r%2 ? 0x88 : 0x8e));
            }
        }
    }
    if (auto * ptr = muse38k_io::mapped(t, 0, data.size(), true)) {
        std::memcpy(ptr, data.data(), data.size());
    } else {
        ggml_backend_tensor_set(t, data.data(), 0, data.size());
    }
}

void step(ggml_backend_t device, ggml_tensor * k, ggml_tensor * v, int nq, int generated, int iteration) {
    const bool observe = generated == 0;
    auto * ctx = ggml_init({1u << 20, nullptr, true});
    assert(ctx);
    auto * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dim, nq, heads);
    auto * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n, nq);
    auto * dst = ggml_flash_attn_ext(ctx,q,k,v,mask,scale,0.f,0.f);
    ggml_set_output(dst);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph,dst);
    assert(ggml_backend_supports_op(device,dst));
    auto * buffer = ggml_backend_alloc_ctx_tensors(ctx,device);
    assert(buffer);
    std::vector<float> data(nq*dim*heads);
    std::vector<uint16_t> visible(n*nq);
    for (int i = 0; i < nq; ++i) {
        for (int h = 0; h < heads; ++h) {
            auto * row = data.data() + (h*nq+i)*dim;
            row[0] = row[1] = 1.f;
        }
        // A different non-contiguous tail is visible to each draft query.
        for (int j = 0; j < nq; ++j) if (j != i && j != 0) visible[i*n+n-1-j] = 0xfc00u;
    }
    ggml_backend_tensor_set(q,data.data(),0,ggml_nbytes(q));
    ggml_backend_tensor_set(mask,visible.data(),0,ggml_nbytes(mask));
    auto phase = lookup<phase_fn>("dense_attention_phase_v1");
    phase(501+iteration,observe ? 8 : -1,generated,nq);
    assert(ggml_backend_graph_compute(device,graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(device);
    phase(0,-1,0,0);
    ggml_backend_tensor_get(dst,data.data(),0,ggml_nbytes(dst));
    double peak = 0.;
    for (int i = 0; i < nq; ++i) for (int h = 0; h < heads; ++h) {
        const int selected = (observe ? n : 24576) - nq + (i ? 2 : 1);
        const double gain = std::exp(2.*scale)*width;
        const double expected = (h < heads/groups ? 4 : -3)*gain/(gain + selected-width);
        for (int x = 0; x < dim; ++x) {
            const float value = data[(i*heads+h)*dim+x];
            assert(std::isfinite(value));
            peak = std::max(peak,std::abs(expected-value));
        }
    }
    std::printf("38k dense mask nq=%d observe=%d rewrite=%d peak_error=%.8g\n",nq,int(observe),iteration,peak);
    std::fflush(stdout);
    assert(peak < (observe ? 0.00025 : 0.0006));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}

void prompt(ggml_backend_t device, ggml_tensor * k, ggml_tensor * v, bool full, int iteration) {
    auto * ctx = ggml_init({1u << 20, nullptr, true});
    assert(ctx);
    auto * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dim, width, heads);
    auto * limits = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, width);
    auto * dst = ggml_flash_attn_ext(ctx, q, k, v, nullptr, scale, 0.f, 0.f);
    dst->src[9] = limits;
    dst->op_params[10] = muse38i::compact_mask_flag;
    ggml_set_output(dst);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph,dst);
    assert(ggml_backend_supports_op(device,dst));
    auto * buffer = ggml_backend_alloc_ctx_tensors(ctx,device);
    assert(buffer);
    std::vector<float> values(heads*width*dim);
    for (int h = 0; h < heads; ++h) for (int i = 0; i < width; ++i) {
        auto * a = values.data() + (h*width+i)*dim;
        a[0] = a[1] = 1.f;
    }
    std::vector<int> boundary(width);
    for (int i = 0; i < width; ++i) boundary[i] = n-width+i;
    ggml_backend_tensor_set(q, values.data(), 0, ggml_nbytes(q));
    ggml_backend_tensor_set(limits, boundary.data(), 0, ggml_nbytes(limits));
    auto phase = lookup<phase_fn>("dense_attention_phase_v1");
    phase(101+iteration, 1024, 0, width);
    assert(ggml_backend_graph_compute(device,graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(device);
    phase(0, -1, 0, 0);
    ggml_backend_tensor_get(dst, values.data(), 0, ggml_nbytes(dst));
    const int selected = full ? n : 32768;
    double peak = 0;
    for (int i = 0; i < width; ++i) for (int h = 0; h < heads; ++h) {
        const double gain = std::exp(2.*scale)*width;
        const double mass = gain / (gain + selected - 2*width + i+1);
        const double expected = (h < heads/groups ? 4 : -3)*mass;
        for (int x = 0; x < dim; ++x) {
            const float value = values[(i*heads+h)*dim+x];
            assert(std::isfinite(value));
            peak = std::max(peak,std::abs(expected-value));
        }
    }
    std::printf("38k graph full=%d rewrite=%d peak_error=%.8g\n",int(full),iteration,peak);
    std::fflush(stdout);
    assert(peak < (full ? 0.00003 : 0.0004));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}
}

int main() {
    auto * device = ggml_backend_cuda_init(0);
    auto * buft = lookup<mapped_fn>("muse_host_kv_type_v1")(ggml_backend_cuda_buffer_type(0));
    assert(device && buft);
    auto * ctx = ggml_init({1u << 20, nullptr, true});
    auto * key = ggml_new_tensor_2d(ctx,GGML_TYPE_Q4_0,dim*groups,n);
    auto * val = ggml_new_tensor_2d(ctx,GGML_TYPE_Q4_0,dim*groups,n);
    ggml_set_name(key, "cache_k_l3");
    ggml_set_name(val, "cache_v_l3");
    auto * k = ggml_view_3d(ctx,key,dim,n,groups,pitch,pitch/2,0);
    auto * v = ggml_view_3d(ctx,val,dim,n,groups,pitch,pitch/2,0);
    auto * run = ggml_view_2d(ctx,key,dim*groups,n-1,pitch,pitch);
    auto * memory = ggml_backend_alloc_ctx_tensors_from_buft(ctx,buft);
    assert(memory);
    auto dirty = lookup<dirty_fn>("muse_lc_dirty_v2");
    const bool full = muse38k::full_prefill();
    for (int pass = 0; pass < 2; ++pass) {
        // Rewrite the same mapped storage with the evidence at a different address.
        const int target = pass ? needle+701 : needle;
        fill(key,true,target);
        fill(val,false,target);
        if (!pass) {
            round_trip(key, muse38k::flag("MUSE_38K_STREAM"));
            round_trip(run, muse38k::flag("MUSE_38K_STREAM"));
        }
        dirty(key->data, n-width, width, key->data);
        dirty(val->data, n-width, width, key->data);
        if (n < 1048576 && (full || muse38k::settings().dual)) prompt(device,k,v,full,pass);
        step(device,k,v,8,0,pass);
        for (int gen : {9,13,17,21,25}) step(device,k,v,gen%8 == 1 ? 8 : 16,gen,pass);
    }
    ggml_backend_buffer_free(memory);
    ggml_free(ctx);
    ggml_backend_free(device);
    std::puts("38k mapped I/O and attention graph passed");
}
