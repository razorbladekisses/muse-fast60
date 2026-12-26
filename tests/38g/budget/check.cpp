#include "muse-draft.h"

#undef NDEBUG
#include <cassert>
#include <limits>
#include <vector>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

int main() {
    using namespace muse_draft;
    constexpr int stride = 16 * 17;
    std::vector<float> flat(16 * stride, 0.f);
    const auto uncertain = predict_budget(flat.data(), stride, 16, 32, 0.f);
    assert(1.0 < uncertain.commits[0] && uncertain.commits[0] < uncertain.commits[1] && uncertain.commits[1] < 2.0);
    assert(uncertain.commits[1] < uncertain.commits[2] && uncertain.commits[2] < uncertain.commits[3]);
    assert(predict_budget(flat.data(), stride, 16, 24, 0.f).commits[3] == 0.0);
    assert(predict_budget(flat.data(), stride, 16, 16, 0.f).commits[2] == 0.0);

    // Allocate exactly the short lattice. A short prediction must never use
    // cache content from a previous wide draft or read beyond its allocation.
    const std::vector<float> short_lattice(8 * stride, 0.f);
    const auto narrow = predict_budget(short_lattice.data(), stride, 8, 16, 0.f);
    assert(narrow.commits[0] == uncertain.commits[0] && narrow.commits[1] == 0.0);
#ifdef _WIN32
    SYSTEM_INFO sys{};
    GetSystemInfo(&sys);
    const size_t page = sys.dwPageSize;
    const auto guard_check = [&](const std::vector<float> & lattice, int rows, const budget_prediction & expected) {
        const size_t bytes = lattice.size() * sizeof(float);
        const size_t rounded = (bytes + page - 1) / page * page;
        auto * pages = static_cast<char *>(VirtualAlloc(nullptr, rounded + page, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
        assert(pages);
        DWORD before = 0;
        assert(VirtualProtect(pages + rounded, page, PAGE_NOACCESS, &before));
        auto * guarded = reinterpret_cast<float *>(pages + rounded - bytes);
        std::copy(lattice.begin(), lattice.end(), guarded);
        assert(predict_budget(guarded, stride, rows, 32, 0.f).commits == expected.commits);
        assert(VirtualFree(pages, 0, MEM_RELEASE));
    };
    guard_check(short_lattice, 8, narrow);
    guard_check(flat, 16, uncertain);
#endif

    auto confident = flat;
    for (int i = 0; i < 16 * 16; ++i) {
        confident[(i / 16) * stride + 16 + (i % 16) * 16] = 20.f;
    }
    const auto peaked = predict_budget(confident.data(), stride, 16, 32, 0.f);
    assert(peaked.commits[0] > uncertain.commits[0] && peaked.commits[1] > uncertain.commits[1]);
    assert(peaked.commits[1] <= 16.);
    assert(predict_budget(nullptr, stride, 16, 32, 0.f).commits[0] == 0.0);
    assert(predict_budget(flat.data(), stride - 1, 16, 16, 0.f).commits[0] == 0.0);
    assert(predict_budget(flat.data(), stride, 12, 16, 0.f).commits[0] == 0.0);
    assert(predict_budget(flat.data(), stride, 16, 16, -1.f).commits[0] == 0.0);
    flat[stride + 16] = std::numeric_limits<float>::infinity();
    assert(predict_budget(flat.data(), stride, 16, 32, 0.f).commits[0] == 0.0);
    flat[stride + 16] = 0.f;

    verifier_budget budget;
    for (int i = 0; i < 4; ++i) {
        assert(budget.begin_width(15, 262144, 4000, 3000, flat.data(), stride, 0.f, 16, true) == 16);
        budget.finish_width(16, 1, 9000);
    }
    for (int i = 0; i < 4; ++i) {
        // The old ladder can spend many rounds drafting 15 tokens. Still
        // obtain a measured narrow baseline in that case.
        assert(budget.begin_width(15, 262144, 4000, 3000, flat.data(), stride, 0.f, 16, true) == 8);
        budget.finish_width(8, 1, 6000);
    }
    for (int round = 9; round <= 16; ++round) {
        const int desired = round == 16 ? 16 : 8;
        assert(budget.begin_width(15, 262144, 4000, 3000, flat.data(), stride, 0.f, 16, true) == desired);
        budget.finish_width(desired, 1, 6000);
    }
    // Scope costs to their context bucket.
    assert(budget.begin_width(15, 1040384, 4000, 3000, flat.data(), stride, 0.f, 32, true) == 16);
    budget.reset_round();
    assert(budget.begin_width(15, 262144, 4000, 3000, flat.data(), stride, 0.f, 32, false) == 16);
    budget.reset_round();
    assert(budget.begin_width(7, 262144, 4000, 3000, short_lattice.data(), stride, 0.f, 32, true) == 8);
    budget.reset_round();
    int visits[4]{};
    for (int i = 0; i < 128; ++i) {
        const int width = budget.begin_width(15, 262144, 4000, 3000, flat.data(), stride, 0.f, 32, true);
        ++visits[width / 8 - 1];
        budget.finish_width(width, width < 24 ? 1 : 6, 6000);
    }
    assert(visits[2] > 4 && visits[3] >= 4);

    verifier_budget depths;
    for (int round = 1; round <= 16; ++round) {
        const int selected = depths.proposal_depth(7, 262144, 15);
        assert(selected == (round == 16 ? 15 : 7));
        const int physical = depths.begin_width(selected, 262144, 4000, 3000,
                                                flat.data(), stride, 0.f, 16, false);
        depths.finish_width(physical, 3, 7000);
    }
    for (int i = 0; i < 4; ++i) {
        // Wide drafts with a narrow verifier remain wide examples for
        // the pre-draft controller, whose cost includes drafting.
        const int physical = depths.begin_width(15, 262144, 4000, 20000,
                                                flat.data(), stride, 0.f, 8, false);
        assert(physical == 8);
        depths.finish_width(physical, 3, 7000);
    }
    assert(depths.proposal_depth(15, 262144, 19) == 7);
    assert(depths.proposal_depth(15, 1040384, 19) == 15);
    assert(depths.proposal_depth(15, 262144, 7) == 7);

    verifier_budget cooldown;
    for (int round = 1; round <= 16; ++round) {
        assert(cooldown.proposal_depth(3, 262144, 15) == (round == 16 ? 7 : 3));
    }
    assert(cooldown.proposal_depth(3, 262144, 3) == 3);

    verifier_budget strong;
    for (int i = 0; i < 4; ++i) {
        int physical = strong.begin_width(7, 262144, 4000, 3000, flat.data(), stride, 0.f, 16, false);
        strong.finish_width(physical, 2, 7000);
        physical = strong.begin_width(15, 262144, 4000, 4000, flat.data(), stride, 0.f, 16, false);
        strong.finish_width(physical, 8, 8000);
    }
    assert(strong.proposal_depth(7, 262144, 19) == 15);
}
