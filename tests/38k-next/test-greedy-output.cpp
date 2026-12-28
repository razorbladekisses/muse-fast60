// Exercise the real CUDA registry using a single reused eight-row output.
// No model weights or server are needed.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "muse-38kn-greedy.h"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace b = muse38kn_burst;
constexpr int vocab = muse38kn_rounds::vocabulary;
constexpr int rows = b::rows;
static_assert(rows == 8 && b::max_rows == 64);
static_assert(b::greedy_rows::prefix(64) == UINT64_MAX && b::greedy_rows::prefix(0) == 0);

template<class T> static T proc(const char * name) {
    const auto fn = reinterpret_cast<T>(ggml_backend_reg_get_proc_address(ggml_backend_cuda_reg(), name));
    assert(fn);
    return fn;
}

int main() {
    const auto begin = proc<b::arm>("muse_38kn_burst_arm_v1");
    const auto reset = proc<b::reset>("muse_38kn_burst_reset_v1");
    const auto save = proc<b::save_greedy>(b::save_symbol);
    auto * gpu = ggml_backend_cuda_init(0);
    auto * ctx = ggml_init({1024*1024, nullptr, true});
    assert(ctx && gpu);
    auto * scores = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, vocab, rows);
    auto * other = ggml_dup_tensor(ctx, scores);
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    assert(buf);
    b::greedy_rows cache;
    for (int n : {16, 32, 64, 16}) {
        reset();
        cache.live = 0;
        assert(cache.winner(0) == -1);
        std::vector<float> raw(size_t(n)*vocab), restored(raw.size(), -77.f);
        std::vector<int> expected(n);
        for (int offset = 0; offset < n; offset += rows) {
            b::choices choice{};
            choice.total = n;
            choice.offset = offset;
            for (int i = 0; i < rows; ++i) {
                const int r = offset + i;
                const int id = r % 2 ? (vocab - 1 - r) : (513 + r);
                auto * p = raw.data() + size_t(r)*vocab;
                std::fill_n(p, vocab, -float(1 + r));
                p[id] = 12.f + r;
                choice.next[i] = id;
                if (i == 1) p[300] = p[id]; // tie across partitions
                if (i == 2) p[2020] = std::numeric_limits<float>::quiet_NaN();
                if (i == 3) choice.suppressed[choice.n_suppressed++] = id;
                if (i == 4) p[2021] = -std::numeric_limits<float>::infinity();
                expected[r] = (i >= 1 && i <= 4) ? -1 : id;
            }
            ggml_backend_tensor_set(scores, raw.data() + size_t(offset)*vocab, 0, ggml_nbytes(scores));
            if (offset + rows < n) {
                assert(begin(gpu, scores, &choice));
                assert(!save(gpu, other, &choice, cache));
            }
            auto bad = choice;
            ++bad.offset;
            assert(!save(gpu, scores, &bad, cache));
            assert(save(gpu, scores, &choice, cache));
            assert(!save(gpu, scores, &choice, cache));
            assert(cache.live == b::greedy_rows::prefix(offset + rows));
        }
        ggml_backend_synchronize(gpu);
        ggml_backend_buffer_clear(buf, 0); // overwrite all compute rows
        for (int r = 0; r < n; ++r) assert(cache.winner(r) == expected[r]);
        assert(cache.winner(n) == -1 && cache.winner(-1) == -1);
        for (int i : {n-1, 8, 2, 1, 3, 0}) {
            cache.restore(cache, restored.data(), i);
            assert(cache.winner(i) == -1);
            const auto at = size_t(i)*vocab;
            assert(!std::memcmp(raw.data()+at, restored.data()+at, vocab*sizeof(float)));
        }
        assert(restored[7*vocab] == -77.f);
        // A raw row may have been edited by a caller. Restore-all must not
        // overwrite it, including when the requested bit is bit 63.
        restored.back() = raw.back() = 321.f;
        cache.restore(cache, restored.data(), -1);
        assert(!cache.live && !std::memcmp(raw.data(), restored.data(), raw.size()*sizeof(float)));
        assert(cache.winner(7) == -1);
    }
    cache.release(cache);
    assert(!cache.device && !cache.host && !cache.live && !cache.release);
    // Simulate the memory backoff without allocating to exhaustion.
    reset();
    cache.cooldown = 1;
    b::choices choice{};
    assert(begin(gpu, scores, &choice));
    assert(!save(gpu, scores, &choice, cache));
    assert(!cache.device && !cache.host && !cache.cooldown && !cache.live);
    reset();
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(gpu);
    std::puts("Strict greedy winners and lazy raw-logit recovery passed for 16, 32 and 64 rows");
}
