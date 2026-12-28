#include "muse-38j-fork.h"
#include "muse-38j-tree-core.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <type_traits>

namespace {

using namespace muse38j;

void check(bool result, const char * message) {
    if (!result) {
        std::fprintf(stderr, "Muse 38j fork test failed: %s\n", message);
        std::exit(1);
    }
}

constexpr std::int32_t verified[] = {
    90, 10, 20, 30, 11, 20, 31,
    90, 10, 20, 30, 11, 20, 31,
    90, 10,
};
constexpr int verified_count = int(sizeof(verified) / sizeof(verified[0]));

void feed(fork_history & history, int offset = 0) {
    for (int i = 0; i < verified_count; ++i) {
        history.update(offset + i, verified[i]);
    }
}

void check_tree(const fork_profile & profile) {
    constexpr int rows = 8;
    constexpr int width = muse38j_pool::narrow_width;
    constexpr int stride = muse38j_pool::narrow_values;
    std::array<float, rows * stride> lattice{};
    for (int d = 1; d < rows; ++d) {
        for (int j = 0; j < width; ++j) {
            lattice[d * stride + j] = float(100 + d * width + j);
        }
    }
    auto * first = lattice.data() + stride;
    first[0] = 20;
    first[1] = 99;
    for (int j = 0; j < width; ++j) {
        first[width + j] = j == 1 ? 0.0f : j == 0 ? -0.01f : -14.0f;
    }

    auto * second = lattice.data() + 2 * stride;
    second[0] = 30;
    second[1] = 31;
    for (int j = 0; j < width; ++j) {
        second[width + j] = j == 1 ? 0.0f : j == 0 ? -0.05f : -14.0f;
    }

    muse38j_tree::settings input{};
    input.lattice_rows = rows;
    input.rows = rows;
    input.anchor = 10;
    input.vocabulary = 256;
    input.leaf_cap = 4;
    ggml_muse_38j_tree_result baseline{};
    ggml_muse_38j_tree_result anchored{};
    muse38j_tree::scratch scratch{};
    check(muse38j_tree::build(input, lattice.data(), stride, baseline, scratch), "baseline tree build");
    input.fork = profile;
    check(muse38j_tree::build(input, lattice.data(), stride, anchored, scratch), "fork-aware tree build");

    const auto first_fork_child = [](const ggml_muse_38j_tree_result & tree) {
        for (int i = 1; i < tree.rows; ++i) {
            const int parent = tree.parent[i];
            if (tree.depth[parent] == 1 && tree.token[parent] == 20) {
                return i;
            }
        }
        return -1;
    };
    check(baseline.token[1] == 99 && anchored.token[1] == 99, "root proposal unchanged");
    const int baseline_child = first_fork_child(baseline);
    check(baseline_child >= 0 && baseline.token[baseline_child] == 31,
            "unadjusted fork uses draft preference");
    const int anchored_child = first_fork_child(anchored);
    check(anchored_child >= 0 && anchored.token[anchored_child] == 30,
            "verified PMI changes actual tree topology");
    check(scratch.divergence[anchored_child] == 2, "second departure re-anchors again");
}

} // namespace

int main(int argc, char **) {
    static_assert(std::is_trivial_v<fork_profile>);
    static_assert(std::is_standard_layout_v<fork_profile>);

    fork_history history;
    fork_profile profile{};
    feed(history);
    if (argc > 1) {
        check(!fork_history::enabled(), "disabled flag");
        check(!history.prepare(verified_count, 10, profile) && profile.size == 0, "disabled snapshot");
        return 0;
    }
    check(fork_history::enabled(), "enabled flag");
    check(history.prepare(verified_count, 10, profile), "verified snapshot");
    check(profile.prefix[1] == 90 && profile.anchor == 10, "prefix before anchor");

    const std::int32_t fork_path[] = {10, 20};
    const float right_branch = fork_multiplier(profile, fork_path, 2, 1, 30);
    const double marginal = 2.0 / (verified_count - 3);
    const double expected_pmi = std::log(((2.0 + 2.0 * marginal) / 4.0) / marginal);
    check(std::abs(right_branch - (1.0 + 0.7 * expected_pmi)) < 1.0e-6,
            "longest target-verified context and calibrated PMI");
    check(fork_multiplier(profile, fork_path, 2, 1, 31) == 1.0f,
            "long context overrides conflicting shorter context");
    check(fork_multiplier(profile, fork_path, 2, 1, 39) == 1.0f, "unseen continuation");
    check(fork_multiplier(profile, fork_path, 2, 0, 30) == 1.0f, "primary path unchanged");
    check(fork_multiplier(profile, fork_path, 2, 2, 30) == 1.0f, "invalid divergence");
    check(fork_multiplier(profile, fork_path, 1, 1, 30) == 1.0f, "no root adjustment");
    const std::int32_t wrong_anchor[] = {12, 20};
    check(fork_multiplier(profile, wrong_anchor, 2, 1, 30) == 1.0f, "foreign anchor");

    const std::int32_t deeper[] = {10, 10, 20};
    const float recent = fork_multiplier(profile, deeper, 3, 2, 30);
    const float distant = fork_multiplier(profile, deeper, 3, 1, 30);
    check(recent > distant && distant > 1.0f, "fork-distance weighting and unsupported-context backoff");

    check_tree(profile);

    profile.size = fork_profile_capacity + 1;
    check(fork_multiplier(profile, fork_path, 2, 1, 30) == 1.0f, "invalid snapshot size");
    check(!history.prepare(verified_count + 1, 10, profile) && profile.size == 0, "stale position");
    check(!history.prepare(verified_count, 12, profile) && profile.size == 0, "anchor mismatch");
    fork_history independent;
    check(!independent.prepare(verified_count, 10, profile), "independent request state");

    const int gap_position = verified_count + 2;
    history.update(gap_position, 10);
    check(!history.prepare(gap_position + 1, 10, profile), "position gap clears prior evidence");
    feed(history, gap_position + 1);
    check(history.prepare(gap_position + 1 + verified_count, 10, profile), "learn after a position gap");
    history.update(gap_position + 1 + verified_count, -1);
    check(!history.prepare(gap_position + 2 + verified_count, 10, profile), "invalid token clears evidence");

    history.reset();
    feed(history);
    for (int i = 0; i < fork_window_size; ++i) {
        history.update(verified_count + i, 1000 + i);
    }
    check(!history.prepare(verified_count + fork_window_size, 1000 + fork_window_size - 1, profile),
            "window eviction and insufficient repeat support");
    feed(history, verified_count + fork_window_size);
    check(history.prepare(2 * verified_count + fork_window_size, 10, profile), "verified history after wrap");
    check(fork_multiplier(profile, fork_path, 2, 1, 30) > 1.0f, "fresh evidence survives wrap");

    history.reset();
    feed(history);
    history.reset();
    check(!history.prepare(verified_count, 10, profile) && profile.size == 0, "request reset");
    history.update(std::numeric_limits<std::int64_t>::max(), 10);
    check(!history.prepare(verified_count, 10, profile), "position overflow guard");
    return 0;
}
