#include "muse-38kn-draft.h"
#include "muse-38kn-copy-policy.h"
#include "muse-38j-tree-policy.h"
#include "muse-branch-pick.h"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <numeric>
#include <vector>

using muse38kn::draft_choice;
using muse38kn::round_scheduler;

struct common_sampler {
    llama_tokens target;
    llama_tokens committed;
};

void common_sampler_free(common_sampler * sampler) { delete sampler; }
void common_sampler_accept(common_sampler * sampler, llama_token token, bool generated) {
    assert(generated);
    sampler->committed.push_back(token);
}

llama_tokens common_sampler_sample_and_accept_n_greedy(common_sampler * sampler, llama_context *,
                                                       const std::vector<int> & indices, const llama_tokens & draft) {
    assert(indices.size() == 1 && draft.empty());
    assert(indices[0] == int(sampler->committed.size()));
    const auto token = sampler->target.at(indices[0]);
    common_sampler_accept(sampler, token, true);
    return {token};
}

const llama_model * llama_get_model(const llama_context *) { return nullptr; }
const llama_vocab * llama_model_get_vocab(const llama_model *) { return nullptr; }
bool llama_vocab_is_eog(const llama_vocab *, llama_token token) { return token == muse_verify::vocabulary - 1; }
bool common_sampler_muse_verify_greedy(const common_sampler *) { return true; }
bool common_sampler_muse_verify_device_commit(const common_sampler *, int) { std::abort(); }
bool common_sampler_muse_can_accept_gpu(common_sampler *, llama_context *, int, llama_token) { std::abort(); }
bool common_sampler_muse_accept_gpu_commit(common_sampler *, llama_context *, llama_token) { std::abort(); }
bool llama_muse_branch_finish_device(llama_context *, const int *, int) { std::abort(); }
common_sampler * common_sampler_clone(common_sampler *) { std::abort(); }
llama_token common_sampler_sample(common_sampler *, llama_context *, int, bool) { std::abort(); }
llama_token_data_array * common_sampler_get_candidates(common_sampler *, bool) { std::abort(); }
void muse38kn_sampling::advance(common_sampler *, int32_t) { std::abort(); }
void ggml_abort(const char *, int, const char *, ...) { std::abort(); }

static void check_width_and_finish_cost() {
    constexpr unsigned all = muse38kn::proposal_pool | muse38kn::proposal_fork | muse38kn::proposal_recycle |
                             muse38kn::proposal_second;
    round_scheduler scheduler;
    auto narrow = scheduler.choose(262000, false, 15, 7, all, true, false);
    assert(narrow.depth == 7 && narrow.features == all);
    scheduler.observe(narrow, 80000, 6);
    narrow = scheduler.choose(262000, false, 15, 7, all, true, false);
    assert(narrow.depth == 7);
    scheduler.observe(narrow, 80000, 6);

    auto wide = scheduler.choose(262000, false, 15, 7, all, true, false);
    assert(wide.depth == 15);
    scheduler.observe(wide, 140000, 8);
    wide = scheduler.choose(262000, false, 15, 7, all, true, false);
    assert(wide.depth == 15);
    scheduler.observe(wide, 140000, 8);
    for (int i = 0; i < 16; ++i) {
        narrow = scheduler.choose(262000, false, 15, 7, all, true, false);
        assert(narrow.depth == 7);
        scheduler.observe(narrow, 80000, 6);
    }
    assert(scheduler.reference_rate(narrow) > scheduler.reference_rate(wide));

    const auto reasoning = scheduler.choose(262000, true, 15, 7, all, true, false);
    const auto mapped = scheduler.choose(1040384, false, 15, 7, all, true, false);
    assert(reasoning.region != narrow.region && mapped.region != narrow.region);
    assert(scheduler.reference_rate(reasoning) == 0 && scheduler.reference_rate(mapped) == 0);
    assert(scheduler.choose(262000, false, 9, 15, all, true, false).depth == 7);
    const auto constrained = scheduler.choose(262000, false, 6, 3, all, true, true);
    assert(constrained.depth == 3 && constrained.arm == -1 && constrained.features == all);
    const auto original = scheduler.choose(262000, false, 15, 15, all, false, false);
    assert(original.depth == 15 && original.arm == -1 && original.features == all);
}

static void check_optional_work() {
    round_scheduler scheduler;
    constexpr unsigned available = muse38kn::proposal_pool | muse38kn::proposal_fork | muse38kn::proposal_recycle;
    bool probed = false;
    bool chose_plain = false;
    for (int i = 0; i < 80; ++i) {
        const auto choice = scheduler.choose(512000, false, 15, 7, available, false, true);
        assert(choice.depth == 7);
        assert((choice.features & ~available) == 0u);
        if (choice.features) {
            probed = true;
            scheduler.observe(choice, 90000, 6);
        } else {
            chose_plain = true;
            scheduler.observe(choice, 45000, 5);
        }
        if (i >= 64 && i % 8 != 7) assert(choice.features == 0);
    }
    assert(probed && chose_plain);
}

static void check_tree_rate() {
    muse38j::tree_budget tree;
    tree.observe(0, 0, 45000, 5, 5., 8);
    tree.observe(0, 2, 60000, 6, 6., 16);
    assert(tree.rate(0, 0, 5., 8) > tree.rate(0, 2, 6., 16));
    assert(tree.rate(0, 0, 5., 8, 60000) < tree.rate(0, 2, 6., 16, 60000));
    assert(tree.rate(0, 3, 6., 16, 60000) == 0.);
}

static void append_prefix(std::vector<int32_t> & history, bool anchor) {
    for (int i = 100; i < (anchor ? 116 : 115); ++i) {
        history.push_back(i);
    }
}

static void check_exact_copy() {
    std::vector<int32_t> history(32, 7);
    append_prefix(history, true);
    const auto source = history.size();
    for (int i = 500; i < 516; ++i) history.push_back(i);
    history.push_back(8);
    append_prefix(history, false);
    const auto check = [&](int anchor, int cap) {
        return muse38kn::find_copy(history.data(), history.size(), anchor, cap);
    };
    const auto wide = check(115, 15);
    assert(wide.count == 15 && wide.first == source && history[wide.first] == 500);
    const auto narrow = check(115, 7);
    assert(narrow.count == 7 && narrow.first == source);
    assert(check(115, 6).count == 0);
    assert(check(114, 15).count == 0);

    history.resize(history.size() - 15);
    history.push_back(9);
    append_prefix(history, true);
    for (int i = 500; i < 507; ++i) history.push_back(i);
    history.push_back(999);
    history.push_back(8);
    append_prefix(history, false);
    assert(check(115, 15).count == 7);
    history[history.size() - 18] = 998;
    assert(check(115, 15).count == 0);

    std::vector<int32_t> other;
    other.insert(other.end(), history.begin(), history.begin() + source + 16);
    other.resize(1040370, 23000);
    append_prefix(other, false);
    assert(muse38kn::find_copy(other.data(), other.size(), 115, 15).count == 0);
    assert(muse38kn::find_copy(nullptr, 99, 115, 15).count == 0);

    muse38kn::copy_policy policy;
    assert(policy.ready());
    policy.observe(2, 7, 1000, 0.);
    assert(policy.ready());
    policy.observe(1, 7, 1000, 0.);
    for (int i = 0; i < 16; ++i) assert(!policy.ready());
    assert(policy.ready());
    policy.observe(7, 7, 1000, 0.02);
    policy.observe(7, 7, 1000, 0.02);
    assert(!policy.ready());
}

static void check_copy_tree() {
    const llama_token anchor = 42;
    llama_tokens proposals(15);
    std::iota(proposals.begin(), proposals.end(), 300);
    muse_branch_plan branch;
    assert(branch.build_copy(anchor, proposals));
    assert(branch.width == 16 && branch.leaves == 1 && branch.deepest == 15 && !branch.race);
    muse_verify::tree verifier{};
    verifier.size = branch.width;
    assert(branch.token[0] == anchor);
    for (int i = 0; i < branch.width; ++i) {
        verifier.token[i] = branch.token[i];
        verifier.parent[i] = branch.parent[i];
        assert(branch.depth[i] == i && branch.parent[i] == i - 1);
        if (i) assert(branch.token[i] == proposals[i - 1] && branch.grafted[i]);
    }
    assert(muse_verify::valid_tree(verifier));

    std::vector<int> indices(branch.width);
    std::iota(indices.begin(), indices.end(), 0);
    const muse_race race;
    for (const int mismatch : {0, 5, 15}) {
        llama_tokens target = proposals;
        target.push_back(88);
        target[mismatch] = 99;
        common_sampler_ptr sampler(new common_sampler{target, {}});
        const auto verified = branch.verify(sampler, nullptr, race, 0, indices);
        assert(verified == sampler->committed);
        assert(int(verified.size()) == mismatch + 1);
        assert(std::equal(verified.begin(), verified.end(), target.begin()));
        assert(verified.back() == 99);
        for (int i = 0; i <= mismatch; ++i) {
            assert(branch.path[i] == i && branch.path_input[i] == branch.token[i]);
        }
    }
    proposals.resize(7);
    assert(branch.build_copy(anchor, proposals));
    assert(branch.width == 8 && branch.deepest == 7 && branch.token[7] == proposals[6]);
    proposals.pop_back();
    assert(!branch.build_copy(anchor, proposals));
}

static void check_native_copy_priority() {
    using muse38kn::prefer_native_copy;
    assert(prefer_native_copy(63, 15, 63));
    assert(prefer_native_copy(31, 15, 31));
    assert(prefer_native_copy(63, 15, 31));
    assert(prefer_native_copy(15, 7, 63));
    assert(prefer_native_copy(7, 0, 63));
    assert(prefer_native_copy(7, 15, 7));
    assert(!prefer_native_copy(63, 15, 15));
    assert(!prefer_native_copy(15, 15, 16));
    assert(!prefer_native_copy(7, 15, 63));
    assert(!prefer_native_copy(0, 7, 63));
}

int main() {
    check_native_copy_priority();
    constexpr auto ng = COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE;
    constexpr auto df = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2;
    assert(muse38kn::copy_compatible({df}));
    assert(muse38kn::copy_compatible({ng, df}));
    assert(muse38kn::copy_compatible({df, ng}));
    assert(!muse38kn::copy_compatible({df, df}));
    assert(!muse38kn::copy_compatible({ng}));
    assert(!muse38kn::copy_compatible({ng, df, ng}));
    assert(!muse38kn::copy_compatible({df, COMMON_SPECULATIVE_TYPE_DRAFT_MTP}));
    assert(!muse38kn::copy_compatible({}));
    check_copy_tree();
    check_width_and_finish_cost();
    check_optional_work();
    check_tree_rate();
    check_exact_copy();
    std::puts("38k-next draft scheduling, whole-round costs, optional proposals, and exact copy checks passed");
}
