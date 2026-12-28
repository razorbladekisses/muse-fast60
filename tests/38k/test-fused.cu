#include "ggml-cuda/muse-38k-tile.cuh"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#include <limits>

namespace {
using namespace muse38k_tile;

void check(cudaError_t e) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e));
    std::abort();
}

template<class T> struct buf {
    T * ptr;
    explicit buf(size_t n) { check(cudaMalloc(&ptr, n*sizeof(T))); }
    explicit buf(const std::vector<T> & data) : buf(data.size()) {
        check(cudaMemcpy(ptr, data.data(), data.size()*sizeof(T), cudaMemcpyHostToDevice));
    }
    ~buf() { check(cudaFree(ptr)); }
};

constexpr int heads = kv_heads*heads_per_kv;
constexpr int n_pages = 7;
constexpr int rows = n_pages*page;
constexpr int words = pitch/sizeof(block_q4_0);
constexpr int bytes16 = 16*heads_per_kv*row_stride*sizeof(half2);
constexpr int slots = 3;

void same(const std::vector<float> & a, const std::vector<float> & b, float tolerance) {
    assert(a.size() == b.size());
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i]) || std::abs(a[i]-b[i]) > tolerance) {
            std::fprintf(stderr, "Element %zu, expected %g got %g\n", i, a[i], b[i]);
            std::abort();
        }
    }
}

// Independent CPU Q4 reader and dense softmax for selected rows of
// every query. Check all output dimensions, including a fully hidden row.
void oracle(const std::vector<block_q4_0> & kv, const std::vector<float> & queries,
        const std::vector<uint16_t> & mask, const std::vector<float> & result, int nq) {
    std::vector<float> unpacked(kv.size()*32);
    for (size_t block = 0; block < kv.size(); ++block) {
        for (int d = 0; d < 32; ++d) {
            const int raw = (kv[block].qs[d%16] >> (d >= 16 ? 4 : 0)) & 15;
            unpacked[block*32+d] = __half2float(__float2half_rn(__half2float(kv[block].d)*(raw-8)));
        }
    }
    std::vector<double> dots(rows);
    double peak_error = 0.;
    for (int i = 0; i < nq; i += nq > 16 ? 17 : 1) {
        for (int h : {0,7,13,15,16,19,29,31}) {
            const auto * q = queries.data() + (i*heads+h)*width;
            const int g = h/heads_per_kv;
            double peak = -std::numeric_limits<double>::infinity();
            double scaled[width];
            for (int x = 0; x < width; ++x) scaled[x] = __half2float(__float2half_rn(q[x]*0.125f));
            for (int j = 0; j < rows; ++j) {
                if (mask[i*rows+j]) continue;
                const auto * k = unpacked.data() + (j*kv_heads+g)*width;
                double dot = 0.;
                for (int x = 0; x < width; ++x) dot += scaled[x]*k[x];
                dots[j] = dot;
                peak = std::max(peak,dot);
            }
            double sum = 0., output[width]{};
            for (int j = 0; j < rows; ++j) {
                if (mask[i*rows+j]) continue;
                const auto * v = unpacked.data() + ((rows+j)*kv_heads+g)*width;
                const double weight = std::exp(dots[j]-peak);
                sum += weight;
                for (int x = 0; x < width; ++x) output[x] += weight*v[x];
            }
            for (int x = 0; x < width; ++x) {
                const float value = result[(i*heads+h)*width+x];
                assert(std::isfinite(value));
                peak_error = std::max(peak_error,std::abs(value-(sum ? output[x]/sum : 0.)));
            }
        }
    }
    std::printf("38k CPU attention oracle nq=%d peak_error=%.8g\n",nq,peak_error);
    std::fflush(stdout);
    assert(peak_error < 0.00015);
}

void run(int nq, bool linear) {
    std::vector<block_q4_0> kv(2*rows*words);
    for (int i = 0; i < int(kv.size()); ++i) {
        kv[i].d = __float2half_rn(float((i*3)%29-14)*0.01f);
        for (int j = 0; j < 16; ++j) kv[i].qs[j] = uint8_t((i*53 + j*19) ^ (i/32+7*j));
    }
    std::vector<float> q(nq*heads*width);
    for (int i = 0; i < int(q.size()); ++i) q[i] = float((i*13+i/17)%99 - 49)*0.015625f;
    std::vector<int> ids{0, 1, 2, 3, 4, 5, 6}, limits(nq);
    std::vector<uint16_t> mask(rows*nq);
    for (int i = 0; i < nq; ++i) {
        limits[i] = rows - nq + i;
        for (int j = 0; j < rows; ++j) {
            mask[i*rows + j] = (j <= limits[i] && (linear || (i != nq-1 && (i+j)%7))) ? 0 : 0xfc00;
        }
    }
    buf<block_q4_0> mem(kv), history(4*page*words);
    buf<int> chosen(ids), lim(limits);
    buf<uint16_t> dense(mask);
    buf<float> query(q), output(q.size());
    auto * k = reinterpret_cast<const char *>(mem.ptr);
    const char * v = k + rows*pitch;
    const input in{reinterpret_cast<const char *>(query.ptr), heads*width*sizeof(float), width*sizeof(float),
                   reinterpret_cast<const half *>(dense.ptr), rows, nq, 0.125f};
    const source src{k,v,chosen.ptr,{},{}};
    const size_t per = size_t(slots)*nq*heads*(width+2);
    buf<float> states(per);
    auto finish = [&]() {
        check(cudaGetLastError());
        finalize<<<nq*heads,128>>>(states.ptr, output.ptr, slots);
        check(cudaGetLastError());
        std::vector<float> result(q.size());
        check(cudaMemcpy(result.data(), output.ptr, result.size()*sizeof(float), cudaMemcpyDeviceToHost));
        return result;
    };
    const dim3 grid(slots, nq/8, kv_heads);
    attention<<<grid,dim3(32,8)>>>(src, in, n_pages, states.ptr);
    const auto reference = finish();
    if (linear) {
        // K and V use bounded strips. The last strip is shorter than the number of slots.
        for (int begin = 0; begin < n_pages; begin += 3) {
            auto partial = in;
            partial.dense_mask = nullptr;
            partial.limits = lim.ptr;
            partial.row_base = begin*page;
            auto part = src;
            part.ids = nullptr;
            part.k += begin*page*pitch;
            part.v += begin*page*pitch;
            attention<true><<<grid,dim3(32,8)>>>(part, partial, std::min(3,n_pages-begin), states.ptr);
            check(cudaGetLastError());
        }
        const auto streamed = finish();
        same(reference, streamed, 0.00015f);
        oracle(kv, q, mask, streamed, nq);
        std::printf("38k compact full attention passed for %d queries\n", nq);
        return;
    }
    std::vector<muse_lc_pages::page_move> plan(n_pages, {-1, -1});
    plan[2].fill = 1;
    plan[5].fill = 0;
    buf<muse_lc_pages::page_move> moves(plan);
    auto active = src;
    active.bank = reinterpret_cast<char *>(history.ptr);
    active.slots = 2;
    active.moves = moves.ptr;
    active.hot_k.prefix = k;
    active.hot_v.prefix = v;
    active.hot_k.prefix_end = active.hot_v.prefix_end = page;
    if (nq == 16) check(cudaFuncSetAttribute(attention<false,16>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, bytes16));
    auto launch = [&] {
        const dim3 g(slots,1,kv_heads);
        if (nq == 16) attention<false,16><<<g,dim3(32,16),bytes16>>>(active,in,n_pages,states.ptr);
        else attention<false,8><<<g,dim3(32,8)>>>(active,in,n_pages,states.ptr);
        check(cudaGetLastError());
    };
    check(cudaMemset(history.ptr, 0x7f, 4*page*pitch));
    launch();
    const auto fresh = finish();
    same(reference, fresh, 0.f);
    oracle(kv, q, mask, fresh, nq);
    std::vector<block_q4_0> filled(4*page*words);
    check(cudaMemcpy(filled.data(), history.ptr, 4*page*pitch, cudaMemcpyDeviceToHost));
    for (int h = 0; h < 4; ++h) {
        const int source_page = h/2*n_pages + (h%2 ? 2 : 5);
        assert(!std::memcmp(filled.data()+h*page*words, kv.data()+source_page*page*words, page*pitch));
    }
    for (int id : {2,5}) {
        plan[id] = {plan[id].fill,-1};
        // Poison both original planes to prove subsequent attention reads the bank.
        for (int i : {id, id+n_pages}) check(cudaMemset(mem.ptr + i*page*words, 0x7f, page*pitch));
    }
    check(cudaMemcpy(moves.ptr, plan.data(), n_pages*sizeof(plan[0]), cudaMemcpyHostToDevice));
    launch();
    same(reference, finish(), 0.0f);
    std::printf("38k fused fill and hit passed for %d queries\n", nq);
}
}
int main() {
    run(8,false);
    run(16,false);
    run(256,true);
}
