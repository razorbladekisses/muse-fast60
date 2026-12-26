#include "muse-branch-pick.h"
#include "muse-group-paths.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include <vector>

struct llama_vocab {};

// Planning needs only vocabulary size and end-of-generation checks.
int32_t llama_vocab_n_tokens(const llama_vocab *) {
    return 1024;
}

bool llama_vocab_is_eog(const llama_vocab *, llama_token token) {
    return token == 7;
}

constexpr int K = muse_branch_plan::k;
constexpr int stride = K * (K + 1);
using lattice = std::array<float, muse_branch_plan::max_rows * stride>;

static int32_t choose_id(int depth, int j) {
    return 30 * depth + j + 40;
}

static lattice make_lattice(int width, int shape, std::mt19937 & rng) {
    lattice data{};
    for (int d = 1; d < width; ++d) {
        float * row = data.data() + stride * d;
        for (int j = 0; j < K; ++j) {
            row[j] = static_cast<float>(choose_id(d, j));
            for (int p = 0; p < K; ++p) {
                float score = 0.f;
                if (shape == 0) {
                    score = j == (d + 3 * p) % K ? 0.f : -30.f;
                } else if (shape == 1) {
                    score = -0.05f * static_cast<float>((j + 3 * p) % K);
                } else if (shape == 2) {
                    score = -0.25f * static_cast<float>((j + 241 * p + 31 * d) % K);
                } else {
                    score = -0.065f * static_cast<float>(rng() % 200u);
                }
                row[K + p * K + j] = score;
            }
        }
    }
    return data;
}

static void check_maps(const int * parent, const int * depth, int width, int leaves) {
    auto paths = muse_plan_group_paths(parent, width);
    assert(paths && paths.count == leaves);
    assert(paths.count <= width / 2);

    std::array<int, muse_branch_plan::max_rows> deepest_by_group{};
    for (int r = 0; r < width; ++r) {
        const int group = paths.query_group[r];
        assert(group >= 0 && group < paths.count);
        assert(paths.maps[group][depth[r]] == r);
        deepest_by_group[group] = std::max(deepest_by_group[group], depth[r]);
        for (int v = r; v >= 0; v = parent[v]) {
            assert(paths.maps[group][depth[v]] == v);
        }
    }
    for (int g = 0; g < width / 2; ++g) {
        std::array<bool, muse_branch_plan::max_rows> seen{};
        for (int d = 0; d < width; ++d) {
            const int r = paths.maps[g][d];
            assert(r >= 0 && r < width && !seen[r]);
            seen[r] = true;
            if (g >= paths.count) {
                assert(r == d);
            } else if (d <= deepest_by_group[g]) {
                assert(depth[r] == d);
                assert(parent[r] == (d ? paths.maps[g][d - 1] : -1));
            }
        }
    }
}

static void check_tree(const muse_branch_plan & plan, const lattice & data, int width, llama_token anchor) {
    assert(plan && plan.width == width);
    assert(plan.parent[0] == -1 && plan.depth[0] == 0 && plan.token[0] == anchor);
    int deepest = 0;
    std::array<int, muse_branch_plan::max_rows> children{};
    for (int r = 1; r < width; ++r) {
        const int parent = plan.parent[r];
        assert(parent >= 0 && parent < r);
        assert(plan.depth[r] == plan.depth[parent] + 1);
        assert(plan.token[r] != 7);
        assert(std::isfinite(plan.score[r]) && plan.score[r] > 0.0);
        ++children[parent];
        deepest = std::max(deepest, plan.depth[r]);
        for (int other = 1; other < r; ++other) {
            assert(plan.parent[other] != parent || plan.token[other] != plan.token[r]);
        }
        const float * row = data.data() + plan.depth[r] * stride;
        if (plan.pred[r] >= 0) {
            assert(plan.pred[r] < K);
            assert(static_cast<llama_token>(row[plan.pred[r]]) == plan.token[r]);
        } else {
            assert(plan.grafted[r]);
            assert(std::find(row, row + K, static_cast<float>(plan.token[r])) == row + K);
        }
    }
    const int leaves = static_cast<int>(std::count(children.begin(), children.begin() + width, 0));
    assert(plan.leaves == leaves && plan.deepest == deepest);
    check_maps(plan.parent, plan.depth, width, leaves);
}

static void check_path_rejections(int width) {
    std::array<int, muse_branch_plan::max_rows> too_many_leaves{};
    too_many_leaves[0] = -1;
    assert(!muse_plan_group_paths(nullptr, width));
    assert(!muse_plan_group_paths(too_many_leaves.data(), 7));
    assert(!muse_plan_group_paths(too_many_leaves.data(), width));
    too_many_leaves[2] = 3;
    assert(!muse_plan_group_paths(too_many_leaves.data(), width));
}

static void check_graft(int width, float temp, const llama_vocab & vocab, std::mt19937 & rng) {
    constexpr llama_token anchor = 29;
    constexpr llama_token outside = 810;
    constexpr int rejoin_index = 6;
    const llama_token rejoin = choose_id(2, rejoin_index);
    auto data = make_lattice(width, 1, rng);
    const int after_rejoin_index = 10;
    for (int j = 0; j < K; ++j) {
        data[3 * stride + K + rejoin_index * K + j] = j == after_rejoin_index ? 0.f : -30.f;
    }
    std::vector<llama_token> prompt;
    for (int j = 0; j < 54; ++j) {
        prompt.push_back(400 + j);
    }
    prompt.push_back(anchor);
    prompt.push_back(outside);
    prompt.push_back(rejoin);
    // Keep an observed child that appears both in DFlash and as a graft.
    prompt.push_back(choose_id(3, after_rejoin_index));
    const llama_tokens repeated(prompt.begin(), prompt.begin() + 55);
    prompt.insert(prompt.end(), repeated.begin(), repeated.end());
    muse_race random;
    random.reset(42, true);
    random.start_history(prompt);
    assert(random.indexed);
    muse_branch_plan plan;
    assert(plan.build(data.data(), stride, width, 1, temp, random, &vocab, anchor));
    check_tree(plan, data, width, anchor);
    int outside_row = -1, rejoin_row = -1, rejoin_child = -1;
    for (int r = 1; r < width; ++r) {
        if (plan.parent[r] == 0 && plan.token[r] == outside) {
            outside_row = r;
            assert(plan.pred[r] == -1 && plan.grafted[r]);
        }
        if (outside_row >= 0 && plan.parent[r] == outside_row && plan.token[r] == rejoin) {
            rejoin_row = r;
            assert(plan.pred[r] == rejoin_index && plan.grafted[r]);
        }
        if (rejoin_row >= 0 && plan.parent[r] == rejoin_row && plan.token[r] == choose_id(3, after_rejoin_index)) {
            rejoin_child = r;
            assert(plan.pred[r] == after_rejoin_index);
        }
    }
    assert(outside_row >= 0 && rejoin_row >= 0 && rejoin_child >= 0);

    // A one-token graft can run out while the grouped verifier still has rows to fill.
    std::vector<llama_token> short_copy(repeated.begin(), repeated.end());
    short_copy.push_back(outside);
    short_copy.insert(short_copy.end(), repeated.begin(), repeated.end());
    random.start_history(short_copy);
    assert(plan.build(data.data(), stride, width, 100, temp, random, &vocab, anchor));
    check_tree(plan, data, width, anchor);
}

static void check_conditioned(int width, const llama_vocab & vocab) {
    constexpr int row_size = 6656;
    constexpr int pool_k = 64;
    std::vector<float> rows(width*row_size);
    for (int d=1; d<width; ++d) {
        float * r=rows.data()+d*row_size;
        float * all=r+stride;
        r[stride+pool_k*(pool_k+1)]=-3864.f;
        for (int j=0; j<pool_k; ++j) {
            all[j]=float(40+64*(d-1)+j);
            if (j<K) r[j]=all[j];
            for (int prev=0; prev<pool_k; ++prev) {
                const float score=j==((prev+43)%pool_k) ? 0.f : -55.f;
                all[pool_k+pool_k*prev+j]=score;
                if (prev<K && j<K) r[K+K*prev+j]=score;
            }
        }
    }
    muse_race random;
    random.reset(42,true);
    muse_branch_plan plan;
    assert(plan.build(rows.data(),row_size,width,1,1.f,random,&vocab,29));
    assert(plan.conditioned);
    check_maps(plan.parent,plan.depth,width,plan.leaves);
    // The first two choices are outside the static shortlist, and the
    // third choice depends on remembering the full predecessor index.
    for (int i=1; i<=3; ++i) {
        assert(plan.parent[i]==i-1 && plan.pred[i]==(43*i)%pool_k);
        assert(plan.token[i]==40+64*(i-1)+plan.pred[i]);
    }
    rows[2*row_size+stride+pool_k*(pool_k+1)]=0.f;
    assert(!plan.build(rows.data(),row_size,width,1,1.f,random,&vocab,29));
}

int main(int argc, char ** argv) {
    assert(argc == 2);
    const bool expect_dynamic = std::string(argv[1]) == "dynamic";
    assert(muse38e::options().dynamic == expect_dynamic);
    assert(muse38e::leaf_cap(8, .98, .01) == 2);
    assert(muse38e::leaf_cap(16, .85, .04) == 7);
    assert(muse38e::leaf_cap(8, .15, .11) == 4);
    assert(muse38e::leaf_cap(16, .15, .11) == 8);

    llama_vocab vocab;
    muse_race random;
    std::mt19937 rng(123);
    for (const int width : {8, 16}) {
        check_conditioned(width,vocab);
        check_path_rejections(width);
        for (const float temp : {0.f, .4f, 1.f, 1.8f}) {
            for (uint32_t seed = 0; seed < 64; ++seed) {
                for (int shape = 0; shape < 4; ++shape) {
                    auto data = make_lattice(width, shape, rng);
                    // EOS can occupy the best draft candidate but is never a verification row.
                    if (seed % 5 == 0) data[stride + 1] = 7.f;
                    random.reset(seed, true);
                    muse_branch_plan plan;
                    assert(plan.build(data.data(), stride, width, 1, temp, random, &vocab, 29));
                    check_tree(plan, data, width, 29);
                }
            }
            check_graft(width, temp, vocab, rng);
        }
    }
    std::cout << "Planner and grouped path tests passed (" << argv[1] << ")\n";
}

