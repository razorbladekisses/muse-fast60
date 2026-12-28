#include "tools/server/muse-38j-tree-policy.h"

#include <cassert>
#include <cstdio>

using muse38j::tree_budget;

static void train(tree_budget & budget, int region, int shape, int elapsed, int committed, double predicted) {
    for (int round = 0; round < 3; ++round) {
        budget.observe(region, shape, elapsed, committed, predicted, muse38j::tree_shapes[shape].rows);
    }
}

int main() {
    tree_budget budget;
    const int short_text = tree_budget::region(4096, false);
    const int short_reasoning = tree_budget::region(4096, true);
    const int long_text = tree_budget::region(262144, false);
    assert(short_text != short_reasoning && short_text != long_text);

    assert(budget.probe(short_text, 16) == 2);
    train(budget, short_text, 2, 1800, 5, 4.);
    assert(budget.probe(short_text, 16) == 0);
    train(budget, short_text, 0, 1000, 3, 3.);
    assert(budget.probe(short_text, 16) == 3);
    train(budget, short_text, 3, 1650, 6, 4.);
    assert(budget.probe(short_text, 16) == 1);
    train(budget, short_text, 1, 1000, 2, 3.);
    assert(budget.probe(short_text, 16) == -1);

    // The same measured widths favor different plans as useful probability moves.
    assert(budget.rate(short_text, 0, 4., 8) > budget.rate(short_text, 2, 4., 16));
    assert(budget.rate(short_text, 2, 7., 16) > budget.rate(short_text, 0, 4., 8));
    assert(budget.rate(short_text, 3, 5., 16) > budget.rate(short_text, 2, 5., 16));
    assert(budget.rate(short_text, 0, 3., 8) > budget.rate(short_text, 1, 3., 8));
    assert(budget.rate(short_text, 3, 12., 4) == 4. / 1650.);

    // Censored rounds or failed timing samples leave the prior rate intact.
    const double prior = budget.rate(short_text, 2, 4., 16);
    budget.observe(short_text, 2, 20, 1, 4., 16, true);
    budget.observe(short_text, 2, 0, 1, 4., 16);
    budget.observe(short_text, 2, 20, 17, 4., 16);
    assert(budget.rate(short_text, 2, 4., 16) == prior);
    assert(budget.rate(short_reasoning, 2, 4., 16) == 0.);
    assert(budget.rate(long_text, 2, 4., 16) == 0.);

    // Narrow-only lattice rounds never request a wide verifier shape.
    for (int round = 0; round < 128; ++round) assert(budget.probe(short_reasoning, 8) < 2);
    assert(budget.probe(long_text, 16) == 2);
    for (int round = 5; round < 15; ++round) assert(budget.probe(short_text, 16) == -1);
    assert(budget.probe(short_text, 16) == 0);

    // An unavailable topology cannot block cold measurements of other widths.
    tree_budget failed;
    for (int round = 0; round < 6; ++round) assert(failed.probe(short_text, 16) == 2);
    assert(failed.probe(short_text, 16) == 0);

    std::puts("Muse 38j tree budget tests passed");
}
