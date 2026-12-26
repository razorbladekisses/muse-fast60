#ifdef NDEBUG
#undef NDEBUG
#endif

#include "muse-38e-block.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <iostream>
#include <iterator>
#include <limits>
#include <random>

namespace {

struct candidate {
    int32_t id;
    double p;
};

using probabilities = std::array<double, 3>;

void near(double actual, double expected, double tolerance = 1e-13) {
    assert(std::isfinite(actual));
    assert(std::abs(actual - expected) <= tolerance);
}

void check_distribution() {
    constexpr auto draw = [](int32_t id) { return id == 0 ? 0.5 : 4.0; };
    const candidate d[] = {{0, 2}, {1, 3}, {2, 0}, {3, -1}};
    muse38e::distribution dist;
    const double fresh = 1 - std::exp(-1.25);
    assert(dist.set(d, 4, -1, .5, draw));
    assert(dist.count == 2);
    near(dist.p[0], 1 - fresh * .6);
    near(dist.p[1], fresh * .6);
    assert(dist.pick(0) == 0);
    assert(dist.pick(dist.p[0]) == 1);
    assert(dist.pick(std::nextafter(1., 0.)) == 1);

    assert(dist.set(d, 4, -1, 0, draw));
    near(dist.p[0], .4);
    near(dist.p[1], .6);
    assert(dist.set(d, 4, -1, 1, draw));
    near(dist.p[0], 1);
    near(dist.p[1], 0);

    const candidate tie[] = {{8, 1}, {7, 1}};
    assert(dist.set(tie, 2, -1, 1, [](int32_t) { return 1.; }));
    assert(dist.pick(.5) == 7);

    assert(dist.set(d + 2, 2, 41, .95, draw));
    assert(dist.count == 1 && dist.pick(.5) == 41);
    assert(!dist.set(d + 2, 2, -1, .95, draw));
    const candidate malformed[] = {{0, std::numeric_limits<double>::infinity()}};
    assert(!dist.set(malformed, 1, 41, .95, draw));

    std::array<candidate, 129> oversized;
    for (size_t i = 0; i < oversized.size(); ++i) {
        oversized[i] = {static_cast<int32_t>(i), 1.};
    }
    assert(dist.set(oversized.data(), 128, -1, .95, draw));
    assert(dist.count == 128);
    assert(!dist.set(oversized.data(), 129, -1, .95, draw));

    const candidate extreme[] = {{0, 1.e-100}, {1, 1.}};
    assert(dist.set(extreme, 2, -1, std::nextafter(1., 0.), draw));
    assert(dist.p[0] > 0. && dist.p[0] < 1.e-110);
    near(dist.p[0] + dist.p[1], 1);
}

void check_joint() {
    constexpr int n_rows = 7;
    const int parent[n_rows] = {-1, 0, 0, 1, 1, 3, 2};
    const int32_t token[n_rows] = {-1, 0, 2, 1, 0, 2, 1};
    const probabilities rows[n_rows] = {
        {{.2, .3, .5}}, {{.1, .6, .3}}, {{.3, .1, .6}}, {{.4, .2, .4}},
        {{.2, .7, .1}}, {{.9, .1, 0.}}, {{.4, .5, .1}},
    };
    muse38e::joint<n_rows> incomplete;
    const candidate root[] = {{0, .2}, {1, .3}, {2, .5}};
    muse38e::distribution law;
    const auto no_draw = [](int32_t) { return .5; };
    assert(law.set(root, 3, -1, 0, no_draw));
    incomplete.add(0, n_rows, parent, token, law);
    assert(!incomplete.pick(.5));

    muse38e::joint<n_rows> joint;
    for (int row = 0; row < n_rows; ++row) {
        const auto & p = rows[row];
        const candidate choices[] = {{0, p[0]}, {1, p[1]}, {2, p[2]}};
        assert(law.set(choices, 3, -1, 0, no_draw));
        joint.add(row, n_rows, parent, token, law);
    }
    const struct { int row; int32_t id; double mass; } expected[] = {
        {0, 1, .3}, {1, 2, .06}, {2, 0, .15}, {2, 2, .3},
        {3, 0, .048}, {3, 1, .024}, {4, 0, .004}, {4, 1, .014},
        {4, 2, .002}, {5, 0, .0432}, {5, 1, .0048}, {6, 0, .02},
        {6, 1, .025}, {6, 2, .005},
    };
    assert(joint.count == static_cast<int>(std::size(expected)));
    near(joint.total, 1);
    double cdf = 0;
    for (const auto & item : expected) {
        const auto * exit = joint.pick(cdf + item.mass * .5);
        assert(exit && exit->row == item.row && exit->id == item.id);
        cdf += item.mass;
        near(exit->cdf, cdf);
    }
}

probabilities target(int last) {
    constexpr probabilities p[] = {{{.15, .7, .15}}, {{.5, .25, .25}}, {{.1, .15, .75}}, {{.5, .3, .2}}};
    return p[last < 0 ? 3 : last];
}

void check_distribution_through_rollouts(double rho) {
    constexpr int n_trials = 130000;
    constexpr int n_outputs = 3;
    constexpr int max_rows = 5;
    std::array<int, 27> counts{};
    std::mt19937_64 engine(8205);
    std::exponential_distribution<double> exponential;
    std::uniform_real_distribution<double> uniform;
    for (int trial = 0; trial < n_trials; ++trial) {
        probabilities field[n_outputs + 3];
        for (auto & row : field) {
            for (double & e : row) e = exponential(engine);
        }
        int last = -1;
        int pos = 0;
        int outcome = 0;
        while (pos < n_outputs) {
            const auto winner = [&](int t) {
                return static_cast<int32_t>(std::min_element(field[t].begin(), field[t].end()) - field[t].begin());
            };
            // Mix long/short branches using future shared draws, including draws
            // after the actual exit position.
            const int n_rows = 3 + static_cast<int>(winner(pos + 2));
            const int parent[max_rows] = {-1, 0, 0, 1, 3};
            const int depth[max_rows] = {0, 1, 1, 2, 3};
            const int32_t token[max_rows] = {
                last, winner(pos), (winner(pos) + 1 + winner(pos + 1) % 2) % 3,
                winner(pos + 1), winner(pos + 2),
            };
            muse38e::joint<max_rows> joint;
            for (int row = 0; row < n_rows; ++row) {
                const auto p = target(token[row]);
                const candidate choices[] = {{0, p[0]}, {1, p[1]}, {2, p[2]}};
                const auto draw = [&](int32_t id) { return field[pos + depth[row]][id]; };
                muse38e::distribution law;
                assert(law.set(choices, 3, -1, rho, draw));
                joint.add(row, n_rows, parent, token, law);
            }
            const auto * exit = joint.pick(uniform(engine));
            assert(exit);

            int32_t reversed[max_rows] = {exit->id};
            int len = 1;
            for (int row = exit->row; row > 0; row = parent[row]) {
                reversed[len++] = token[row];
            }
            for (int i = len - 1; i >= 0 && pos < n_outputs; --i, ++pos) {
                last = reversed[i];
                outcome = 3 * outcome + last;
            }
        }
        ++counts[outcome];
    }
    double chi_squared = 0;
    double max_error = 0;
    for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
            for (int c = 0; c < 3; ++c) {
                const double prob = target(-1)[a] * target(a)[b] * target(b)[c];
                const double expected = n_trials * prob;
                const double error = counts[9 * a + 3 * b + c] - expected;
                chi_squared += error * error / expected;
                max_error = std::max(max_error, std::abs(error) / n_trials);
            }
        }
    }
    assert(chi_squared < 65.);
    assert(max_error < .003);
    std::cout << "rho=" << rho << " n=" << n_trials
              << " chi-squared=" << chi_squared << " max-error=" << max_error << '\n';
}

} // namespace

int main() {
    check_distribution();
    check_joint();
    for (double rho : {0., .5, .95, .99, .999, 1.}) check_distribution_through_rollouts(rho);
}
