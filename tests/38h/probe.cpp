#include "muse-38h-probe.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <functional>
#include <vector>

using namespace muse38h::probe;

static void check(const std::vector<float> & logits, int token) {
    // Build uneven reusable partials and merge them in both orders.
    partial parts[13];
    std::fill_n(parts, 13, empty());
    for (size_t i = 0; i < logits.size(); ++i) add(parts[i%13], logits[i]);
    partial fwd = empty(), rev = empty();
    for (int i = 0; i < 13; ++i) {
        fwd = merge(fwd, parts[i]);
        rev = merge(parts[12 - i], rev);
    }
    auto sorted = logits;
    std::sort(sorted.begin(), sorted.end(), std::greater<float>{});
    const double maximum = sorted.front();
    double sum = 0.;
    for (float logit : logits) sum += std::exp(double(logit) - maximum);
    const double normalizer = std::log(sum);

    for (partial group : {fwd, rev}) {
        const auto got = normalize({777, token}, group, logits[token]);
        assert(got.sample.position == 777 && got.sample.token == token);
        assert(std::abs(got.best_logp + normalizer) < 0.0001);
        assert(std::abs(got.second_logp - (double(sorted[1]) - maximum - normalizer)) < 0.0001);
        assert(std::abs(got.actual_logp - (double(logits[token]) - maximum - normalizer)) < 0.0001);
    }
}

int main() {
    check({2.f, 2.f, 2.f, -2.f}, 1); // tie at the top counts twice
    check({-300.f, -600.f, -301.f}, 1); // actual token can be far below the top two
    check({10000.f, 9999.f, 9999.f, 9991.f}, 0);
    check({9999.f, 10000.f}, 0); // empty tiles are neutral
    check(std::vector<float>(200000, 1.f), 147000); // large, uniform vocabulary
    std::vector<float> logits;
    for (int i = 0; i < 200000; ++i) logits.push_back(float((i*37)%491) * 0.07f - 10.f);
    check(logits, 12345);

    auto p = empty();
    add(p, 0.f);
    assert(std::isnan(normalize({1, 0}, p, NAN).actual_logp));
    assert(std::isnan(normalize({1, 0}, empty(), 0.f).actual_logp));
    for (float invalid : {NAN, INFINITY, -INFINITY}) {
        auto bad = empty();
        add(bad, invalid);
        const auto got = normalize({1, 0}, merge(p, bad), 0.f);
        assert(std::isnan(got.best_logp) && std::isnan(got.second_logp) && std::isnan(got.actual_logp));
    }
}
