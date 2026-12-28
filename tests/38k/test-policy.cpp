#include "ggml-cuda/muse-38k-policy.h"
#include "muse-38k-io.h"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <limits>
#include <random>

using namespace muse38k;
int main() {
    const options all{true, true, true, true};
    assert(!make_plan(all, 4097, 128, 16, 32, 36, true).count);
    assert(!make_plan(all, 128, 128, 16, 32, 36, true).count);
    assert(!make_plan(all, 512, 128, -1, 32, 36, true).count);
    assert(!make_plan(all, 512, 128, 16, 32, 79, true).count);
    auto p = make_plan(all, 4096, 96, 16, 32, 36, true);
    assert(p.count == 24 && p.promote == 6 && p.channels == 4);
    assert(neighbor(p, 16, 0) == -1 && neighbor(p, 17, 0) == 16);
    assert(neighbor(p, 4063, 255) == -1 && neighbor(p, 4062, 252) == 4063);
    assert(neighbor(p, 301, 251) == -1 && neighbor(p, 301, 256) == -1);
    assert(preference(0,0) == -1 && preference(1,1) == -1);
    assert(preference(4,2) == 0 && preference(0,1) == 1);
    assert(!make_plan(all,4096,128,16,32,0,false).rerank);
    assert(!make_plan(all,4096,128,16,32,0,false).span);
    assert(!make_plan({},4096,128,16,32,0,true).count);
    lanes ranks{};
    for (int c = 0; c < max_channels; ++c) for (int j = 0; j < capacity; ++j)
        ranks.top[c][j] = packed(10, 20+100*c+j);
    shortlist chosen{};
    combine(p,ranks,0,chosen);
    int count[2] = {};
    for (int i = 0; i < chosen.count; ++i) ++count[(chosen.ids[i]/100)&1];
    assert(count[0] > count[1] && count[1] > 0);
    std::mt19937 gen(37219);
    for (int i = 0; i < 4096; ++i) {
        const int n = 257+int(gen()%3840);
        const int take = 8+int(gen()%240);
        const int sinks = int(gen()%(take/4+1));
        const int recent = int(gen()%(take/2+1));
        const int reserve = int(gen()%(take-sinks-recent+1));
        const int flags = int(gen()%16);
        options cfg{bool(flags&1),bool(flags&2),bool(flags&4),bool(flags&8)};
        const auto b = make_plan(cfg,n,take,sinks,recent,reserve,i%2 != 0);
        if (!b.count) continue;
        assert(b.promote*2 <= take-sinks-recent-reserve && b.count <= capacity);
        for (int c = 0; c < b.channels; ++c) for (int j = 0; j < b.count; ++j)
            ranks.top[c][j] = gen()%7 ? packed(71, sinks+gen()%(n-sinks-recent)) : 0;
        shortlist in{}, out{};
        combine(b, ranks, int(gen()%3)-1, in);
        uint64_t hits[capacity]{};
        for (int j = 0; j < in.count; ++j) hits[j] = packed(10, (j << 8) | (j%2 ? 255 : 0));
        choose(b,in,hits,out);
        assert(in.count <= b.count && out.count <= b.promote);
        for (int j = 0; j < out.count; ++j) {
            assert(out.ids[j] >= b.first && out.ids[j] < b.stop);
            assert(std::find(out.ids, out.ids+j, out.ids[j]) == out.ids+j);
        }
    }
    const auto limit = std::numeric_limits<size_t>::max();
    muse38k_io::check_size(limit,limit-32,32);
    for (int i : {0,1,2}) {
        bool threw = false;
        try {
            if (!i) muse38k_io::check_size(10,11,0);
            if (i==1) muse38k_io::check_size(limit,limit-32,33);
            if (i==2) muse38k_io::check_size(1,1,limit);
        } catch (const std::runtime_error &) { threw = true; }
        assert(threw);
    }
    std::puts("38k policy, cue boundaries, group preference and slot bounds passed");
}
