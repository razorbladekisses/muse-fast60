// Drive the exact host-side graph adapter with a delayed fake device queue.
// No llama weights, runtime, GPU, timing or benchmark data are required.
#include "muse-38h-reader.h"
#include "muse-38h-evidence.h"
#include <cassert>
#include <memory>
#include <numeric>
#include <stdexcept>

using namespace muse38h;
namespace {
std::vector<probe::result> delayed;
int destroyed = 0;
bool backpressure = false;
bool unavailable = false;
int reap(probe::state &, probe::result * out, int capacity, bool drain) {
    if (!drain) return 0;
    int n = (std::min)(capacity, int(delayed.size()));
    std::copy_n(delayed.begin(), n, out);
    delayed.erase(delayed.begin(), delayed.begin()+n);
    return n;
}
void destroy(probe::state &) {
    assert(delayed.empty());
    ++destroyed;
}
bool submit(probe::state & state, ggml_backend *, const ggml_tensor *, const probe::input * points, int n) {
    if (unavailable) {
        state.failed = true;
        return false;
    }
    state.reap = reap;
    state.destroy = destroy;
    state.full = backpressure;
    if (backpressure) {
        backpressure = false;
        return false;
    }
    for (int i = 0; i < n; ++i) {
        // Page 17 contradicts a concentrated target distribution.
        const bool special = points[i].position / history::page_size == 17;
        delayed.push_back({points[i], special ? -14.f : -0.01f, -0.01f, -5.0f});
    }
    return true;
}
void publish(uint64_t id, const float * scores, int pages) {
    page_hints.update(id, scores, pages);
}
void check_batch(reader & r, int start, int n, const std::vector<int32_t> & tokens) {
    std::array<int8_t, 256> flags{};
    std::array<int32_t, 256> positions{};
    std::iota(positions.begin(), positions.end(), start);
    uint32_t outputs = 0;
    reader::selection s(&r, outputs, flags.data(), positions.data(), tokens.data()+start, n);
    assert(outputs == uint32_t(s.count) && s.count == n/64);
    for (int i = 0; i < s.count; ++i) {
        assert(s.rows[i] >= 0 && s.rows[i]+1 < n && flags[s.rows[i]]);
        assert(s.points[i].position == positions[s.rows[i]+1]);
        assert(s.points[i].token == tokens[s.points[i].position]);
        if (i) assert(s.rows[i-1] < s.rows[i]);
    }
    s.restore();
    assert(outputs == 0 && std::count(flags.begin(), flags.end(), 1) == 0);
    s.enqueue(nullptr, nullptr);
}

void pipeline() {
    auto r = std::make_unique<reader>(submit, publish);
    std::vector<int32_t> prompt(65536+128);
    std::iota(prompt.begin(), prompt.end(), 100);
    for (int i = 0; i < 65536; i += 512) {
        r->begin(9, prompt.data(), i, 512, false);
        backpressure = i%2048 == 0;
        const int width = i < 32768 ? 256 : 64;
        for (int j = i; j < i+512; j += width) check_batch(*r, j, width, prompt);
        r->finish(true);
    }
    r->begin(9, prompt.data(), 65536, 8, true);
    assert(r->observed == 1024 && r->dropped == 0 && delayed.empty());
    auto pages = page_hints.select(9, 16, 224, 48, 36);
    assert(pages.count > 0 && pages.ids[0] == 17);
    r->finish(true);
    // The next request shares the exact prefix through page 17.
    r->begin(10, prompt.data(), 32768, 8, true);
    assert(page_hints.select(9, 0, 96, 48, 36).count == 0);
    assert(page_hints.select(10, 16, 96, 48, 36).ids[0] == 17);
    r->finish(true);
    // One changed token invalidates the remainder of the document.
    ++prompt[16*256+7];
    r->begin(11, prompt.data(), 32768, 8, true);
    auto rebuilt = std::make_unique<history>();
    rebuilt->rebase(prompt.data(), 32768);
    // Earlier pages may still have valid evidence, and token-only hints
    // may exist after the edit. Old model scores must stop at the edit.
    for (int page = 16; page < 128; ++page) {
        float current = 0;
        for (int i = 0; i < page_hints.count; ++i) {
            if (page_hints.ranked[i].page == page) current = page_hints.ranked[i].score;
        }
        assert(current == rebuilt->scores()[page]);
    }
    r->finish(true);
    r->begin(12, prompt.data(), 0, 256, false);
    check_batch(*r, 0, 256, prompt);
    r->finish(false);
    assert(delayed.empty() && page_hints.count == 0 && r->new_request(12));

    // The detector should never touch sampler-visible outputs.
    std::array<int32_t, 256> positions{};
    std::iota(positions.begin(), positions.end(), 0);
    std::array<int8_t, 256> mask{};
    r->begin(13, prompt.data(), 0, 256, false);
    uint32_t count = 1;
    mask.back() = 1;
    {
        reader::selection s(r.get(), count, mask.data(), positions.data(), prompt.data(), 256);
        assert(!s.count && count == 1 && mask.back() == 1);
    }
    count = 0;
    mask.back() = 0;
    try {
        reader::selection s(r.get(), count, mask.data(), positions.data(), prompt.data(), 256);
        assert(count == 4);
        throw std::runtime_error("failed graph");
    } catch (const std::runtime_error &) {}
    assert(count == 0 && std::count(mask.begin(), mask.end(), 1) == 0);
    positions.back() = 8;
    {
        reader::selection s(r.get(), count, mask.data(), positions.data(), prompt.data(), 256);
        assert(count == 0);
    }
    unavailable = true;
    check_batch(*r, 0, 256, prompt);
    assert(r->dropped == 4);
    r->finish(true);
    r.reset();
    assert(destroyed == 1);
}

void appended_turns() {
    auto book = std::make_unique<history>();
    std::vector<int32_t> prompt(8193, 12);
    for (int i = 63; i < int(prompt.size()); i += 113) prompt[i] = 100 + i;
    // Reuse a non-page-aligned prefix. A fully matched earlier page keeps
    // its model evidence. The incomplete page gets its lexical score only.
    book->append(prompt.data(), 850);
    book->accept({{583, prompt[583]}, -14.f, -0.01f, -5.f});
    book->accept({{801, prompt[801]}, -14.f, -0.01f, -5.f});
    const float carried = book->scores()[2];
    assert(carried > 0.15f);
    for (int n : {850, 851, 1833, 2048, 8193}) {
        book->rebase(prompt.data(), n);
        auto fresh = std::make_unique<history>();
        fresh->rebase(prompt.data(), n);
        assert(book->size() == n && book->scores()[2] == carried);
        for (int page = 0; page <= book->pages(); ++page) {
            if (page != 2) assert(book->scores()[page] == fresh->scores()[page]);
        }
    }
    prompt[1] = 67;
    book->rebase(prompt.data(), 8193);
    auto fresh = std::make_unique<history>();
    fresh->rebase(prompt.data(), 8193);
    assert(std::equal(book->scores(), book->scores()+book->pages(), fresh->scores()));
}

void restored_history() {
    auto book = std::make_unique<history>();
    std::vector<int32_t> prompt(history::max_tokens, 34);
    // A fresh, disk-restored prefix has no model scores. A new transition
    // in an otherwise constant sequence should receive a lexical prior.
    prompt[33*256+77] = 123;
    book->rebase(prompt.data(), history::max_tokens);
    assert(book->pages() == 4096 && book->scores()[33] > 0);
    assert(book->scores()[32] == 0 && book->scores()[34] == 0);
    book->append(prompt.data(), 1);
    assert(book->size() == history::max_tokens);
    book->rebase(prompt.data(), 33*256+77);
    assert(book->pages() == 33 && book->scores()[33] == 0);
    book->rebase(nullptr, 0);
    assert(!book->size());
}
} // namespace

int main() {
    pipeline();
    restored_history();
    appended_turns();
}
