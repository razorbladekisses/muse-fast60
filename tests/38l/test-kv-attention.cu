#include "ggml-cuda/muse-38j-paged-kernel.cuh"
#include "ggml-cuda/muse-38j-split-merge.cuh"
#include "ggml-cuda/muse-38l-kv-collapse.cuh"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
using namespace muse38j_paged;
using muse38j_split::partition;

void check(cudaError_t status) {
    if (status == cudaSuccess) return;
    std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(status));
    std::abort();
}

template<class T> struct allocation {
    T * data;
    explicit allocation(size_t n) { check(cudaMalloc(&data, n*sizeof(T))); }
    explicit allocation(const std::vector<T> & v) : allocation(v.size()) {
        check(cudaMemcpy(data,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));
    }
    ~allocation() { check(cudaFree(data)); }
};

constexpr int heads = 32;
constexpr int slots = 4;
constexpr int peer_slots = 3;
constexpr int n_pages = 8;
constexpr int row_blocks = pitch/sizeof(block_q4_0);
constexpr int state_width = muse38l_kv::state_width;

void verify(int nq, int first, int end) {
    std::vector<block_q4_0> key(n_pages*page*row_blocks), value(key.size());
    uint32_t seed = 8493;
    auto random = [&]() {
        seed = 1664525*seed + 1013904223;
        return seed;
    };
    for (auto * collection : {&key, &value}) {
        for (auto & block : *collection) {
            block.d = __float2half_rn(0.004f*(1+(random()%11)));
            for (auto & q : block.qs) q = uint8_t(random() >> 24);
        }
    }
    std::vector<float> query(nq*heads*width);
    for (auto & q : query) q = int(random()%257)/128.0f - 1.0f;
    const int row_count = n_pages*page;
    const int history = row_count - 16;
    uint32_t physical[16] = {};
    int parents[16] = {};
    parents[0] = -1;
    for (int i = 0; i < nq; ++i) {
        physical[i] = uint32_t(history + i);
        if (i) parents[i] = (i-1)/2;
    }
    std::vector<int32_t> desc(muse38j::tree_mask_words(nq));
    assert(muse38j::plan_tree_mask(desc.data(), nq, history, row_count, physical, parents));
    // Use the same unsorted pages and mask on both sides. They include hidden sibling rows.
    const std::vector<int> selected{4,1,7,0,6,2,3};
    const int pages = int(selected.size());
    const size_t words = size_t(nq)*heads*state_width;
    const size_t output = size_t(nq)*heads*width;
    allocation<block_q4_0> k(key), v(value);
    allocation<block_q4_0> pk(std::vector<block_q4_0>(key.begin()+first*row_blocks,key.begin()+end*row_blocks));
    allocation<block_q4_0> pv(std::vector<block_q4_0>(value.begin()+first*row_blocks,value.begin()+end*row_blocks));
    allocation<float> q(query), states((slots+1)*words), peer_state(peer_slots*words);
    allocation<int> ids(selected);
    allocation<int32_t> tree(desc);
    allocation<float> lhs(output), rhs(output);
    input in{reinterpret_cast<const char *>(q.data), heads*width*sizeof(float), width*sizeof(float),
        nullptr, 0, tree.data, nq, 0.125f};
    source src{reinterpret_cast<const char *>(k.data), reinterpret_cast<const char *>(v.data), ids.data, {}, {}, {}};
    const dim3 threads(32,8);
    attention<false,8,false,true><<<dim3(slots,nq/8,2),threads>>>(
        src,in,pages,partition::all,states.data);
    check(cudaGetLastError());
    muse38j_split::merge<<<nq*heads,width>>>(states.data,lhs.data,width,slots);
    check(cudaGetLastError());
    src.peer_begin=first;
    src.peer_end=end;
    attention<false,8,false,true,true><<<dim3(slots,nq/8,2),threads>>>(
        src,in,pages,partition::all,states.data);
    check(cudaGetLastError());
    src.peer_only=true;
    src.base_row=first;
    src.k=reinterpret_cast<const char *>(pk.data);
    src.v=reinterpret_cast<const char *>(pv.data);
    attention<false,8,false,false,true><<<dim3(peer_slots,nq/8,2),threads>>>(
        src,in,pages,partition::all,peer_state.data);
    check(cudaGetLastError());
    muse38l_kv::collapse<<<nq*heads,width>>>(peer_state.data,states.data+slots*words,peer_slots);
    check(cudaGetLastError());
    muse38j_split::merge<<<nq*heads,width>>>(states.data,rhs.data,width,slots+1);
    check(cudaGetLastError());
    std::vector<float> expected(output), actual(output);
    check(cudaMemcpy(expected.data(),lhs.data,output*sizeof(float),cudaMemcpyDeviceToHost));
    check(cudaMemcpy(actual.data(),rhs.data,output*sizeof(float),cudaMemcpyDeviceToHost));
    double max_error=0.0, max_value=0.0, squared_error=0.0, squared_value=0.0;
    for (size_t i=0;i<output;++i) {
        assert(std::isfinite(expected[i]) && std::isfinite(actual[i]));
        const double delta=double(expected[i])-actual[i];
        max_error=std::max(max_error,std::abs(delta));
        max_value=std::max(max_value,std::abs(double(expected[i])));
        squared_error+=delta*delta;
        squared_value+=double(expected[i])*expected[i];
    }
    const double rms=std::sqrt(squared_error/output);
    std::printf("Muse 38l KV split width=%d secondary rows=%d..%d max_error=%g rms=%g\n",nq,first,end,max_error,rms);
    assert(max_error <= 1e-4 + 1e-3*max_value);
    assert(rms <= 1e-5 + 5e-4*std::sqrt(squared_value/output));
}
}

int main() {
    check(cudaSetDevice(0));
    for (int nq : {8,16}) {
        verify(nq, page, 5*page);
        verify(nq, 5*page, 6*page);
        verify(nq, 0, n_pages*page);
    }
}

