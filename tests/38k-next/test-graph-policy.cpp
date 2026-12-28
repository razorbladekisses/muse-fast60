#include "muse-38kn-graph-policy.h"

#include <cassert>
#include <cstdio>
#include <vector>

using muse38kn_graph::op;

static auto plan(const std::vector<op> & nodes) {
    return muse38kn_graph::plan(int(nodes.size()), [&](int i) { return nodes[i]; });
}

int main() {
    static_assert(muse38kn_graph::verify_width(8));
    static_assert(muse38kn_graph::verify_width(16));
    static_assert(!muse38kn_graph::verify_width(7));
    static_assert(!muse38kn_graph::verify_width(24));

    auto mixed = plan({
        op::passive, op::compute, op::attention, op::compute, op::compute,
        op::attention, op::eager, op::passive, op::compute, op::attention,
        op::attention, op::compute, op::terminal, op::compute, op::eager,
    });
    assert(mixed[0].end == 6 && mixed[0].attention);
    assert(mixed[7].end == 12 && mixed[7].attention);
    for (int i : {1, 5, 6, 8, 12, 13, 14}) assert(mixed[i].end == 0);

    auto short_run = plan({op::compute, op::attention, op::passive, op::eager});
    assert(short_run[0].end == 0);

    std::vector<op> wide(muse38kn_graph::max_nodes + 18, op::compute);
    wide.back() = op::terminal;
    auto long_run = plan(wide);
    assert(long_run[0].end == muse38kn_graph::max_nodes);
    assert(!long_run[0].attention);
    assert(long_run[muse38kn_graph::max_nodes].end == int(wide.size() - 1));

    auto eager_tail = plan({op::compute, op::compute, op::compute, op::attention});
    assert(eager_tail[0].end == 0);
    assert(plan({}).empty());
    std::puts("38k-next graph segment planning passed");
}
