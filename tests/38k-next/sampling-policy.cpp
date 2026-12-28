#include "muse-38kn-sampling.h"
#include "muse-38kn-sampling-math.h"
#include "llama.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <vector>

namespace sample = muse38kn_sampling;

static void check(bool ok, int line) {
    if (!ok) {
        std::fprintf(stderr, "sampling test failed on line %d\n", line);
        std::abort();
    }
}
#define CHECK(ok) check(bool(ok), __LINE__)

using sampler_owner = std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)>;

static sampler_owner make_sampler(const sample::options & config, uint32_t seed, int vocab, bool penalties) {
    sampler_owner chain(llama_sampler_chain_init(llama_sampler_chain_default_params()), llama_sampler_free);
    if (penalties) {
        llama_sampler_chain_add(chain.get(), llama_sampler_init_penalties(
                vocab, 6, config.repeat, config.frequency, config.presence));
    }
    llama_sampler_chain_add(chain.get(), llama_sampler_init_top_k(config.top_k));
    for (int s = 0; s < config.num_stages; ++s) {
        switch (config.stages[s]) {
            case sample::stage::temperature:
                llama_sampler_chain_add(chain.get(), llama_sampler_init_temp(config.temperature));
                break;
            case sample::stage::top_p:
                llama_sampler_chain_add(chain.get(), llama_sampler_init_top_p(config.top_p, config.min_keep));
                break;
            case sample::stage::min_p:
                llama_sampler_chain_add(chain.get(), llama_sampler_init_min_p(0.04f, config.min_keep));
                break;
        }
    }
    llama_sampler_chain_add(chain.get(), llama_sampler_init_dist(seed));
    return chain;
}

static void check_sampling() {
    constexpr int vocab = 161;
    constexpr int old_ids[] = {12, 1, 12, 5, 23, 5};
    constexpr uint32_t seed = 3127;
    for (bool penalties : {false, true}) {
        for (const auto top_k : {1, 7, 64, 128}) {
            for (int order = 0; order < 2; ++order) {
                sample::plan p{};
                p.vocab = vocab;
                p.width = 1;
                p.parent[0] = -1;
                auto & config = p.sampler;
                config.top_k = top_k;
                config.temperature = 0.55f;
                config.top_p = 0.91f;
                config.min_logit_delta = std::log(0.04f);
                config.min_keep = 3;
                config.num_stages = 3;
                config.stages[0] = order ? sample::stage::temperature : sample::stage::top_p;
                config.stages[1] = sample::stage::min_p;
                config.stages[2] = order ? sample::stage::top_p : sample::stage::temperature;
                if (penalties) {
                    config.repeat = 1.15f;
                    config.frequency = 0.026f;
                    config.presence = -0.15f;
                    CHECK(sample::build_penalty_counts(p, old_ids, 6, 6));
                }
                CHECK(sample::valid_plan(p));
                auto chain = make_sampler(config, seed, vocab, penalties);
                if (penalties) {
                    for (const auto id : old_ids) llama_sampler_accept(chain.get(), id);
                }
                std::mt19937 draws(seed);
                std::uniform_real_distribution<double> dist;
                std::vector<llama_token_data> raw(vocab);
                std::vector<sample::candidate> ranked(vocab);
                int tested = 0;
                for (int trial = 0; trial < 19; ++trial) {
                    for (int i = 0; i < vocab; ++i) {
                        const float v = float((i * 11 + trial * (i + 7)) % 179 - 89) / 32.0f + float(i) * 0.0001f;
                        raw[i] = {i, v, 0.0f};
                        ranked[i] = {v, i};
                    }
                    for (int i = 0; i < p.penalties[0].size; ++i) {
                        const auto & row = p.penalties[0];
                        const int id = row.ids[i];
                        ranked[id].logit = sample::penalize(ranked[id].logit, row.counts[i], config);
                    }
                    std::sort(ranked.begin(), ranked.end(), [](auto a, auto b) { return a.logit > b.logit; });
                    llama_token_data_array data{raw.data(), raw.size(), -1, false};
                    llama_sampler_apply(chain.get(), &data);
                    CHECK(data.selected >= 0);
                    const double draw = dist(draws);
                    const auto actual = sample::choose(ranked.data(), config, false, 0, 0, draw);
                    const auto raced = sample::choose(ranked.data(), config, true, 9824, trial, draw);
                    if (actual >= 0) {
                        CHECK(actual == data.data[data.selected].id);
                        ++tested;
                    }
                    if (raced >= 0) {
                        double best = HUGE_VAL;
                        int expected = -1;
                        for (size_t i = 0; i < data.size; ++i) {
                            if (data.data[i].p <= 0.0f) continue;
                            const double t = sample::race_draw(9824, trial, data.data[i].id) / data.data[i].p;
                            if (t < best) {
                                best = t;
                                expected = data.data[i].id;
                            }
                        }
                        CHECK(raced == expected);
                    }
                }
                CHECK(tested >= 14);
            }
        }
    }
}

static void check_guards() {
    sample::options config{};
    config.top_k = 2;
    config.num_stages = 1;
    config.stages[0] = sample::stage::top_p;
    config.top_p = 0.5f;
    const sample::candidate exact_tie[] = {{4.0f, 1}, {4.0f, 3}, {0.1f, 8}};
    CHECK(sample::choose(exact_tie, config, false, 0, 0, 0.22) < 0);
    config.num_stages = 0;
    const sample::candidate cutoff_tie[] = {{5.0f, 1}, {4.0f, 3}, {4.0f, 8}};
    CHECK(sample::choose(cutoff_tie, config, true, 7, 9, 0.22) < 0);

    sample::plan p{};
    p.width = 4;
    p.vocab = 65;
    p.sampler.top_k = 4;
    p.race = true;
    p.parent[0] = -1;
    p.token[1] = 10; p.depth[1] = 1;
    p.token[2] = 11; p.depth[2] = 1;
    p.parent[3] = 1; p.token[3] = 7; p.depth[3] = 2;
    CHECK(sample::valid_plan(p));

    constexpr int ids[] = {3, 12, 10};
    CHECK(sample::build_penalty_counts(p, ids, 3, 3));
    CHECK(p.penalties[3].size == 2);
    CHECK(p.penalties[3].ids[0] == 7 && p.penalties[3].counts[0] == 1);
    CHECK(p.penalties[3].ids[1] == 10 && p.penalties[3].counts[1] == 2);

    int32_t row_sample[] = {10, 7, -1, 61};
    sample::receipt got{};
    sample::walk(p, row_sample, got);
    CHECK(got.count == 3 && got.row[2] == 3 && got.token[2] == 61);
    CHECK(sample::valid_receipt(p, got));
    got.row[1] = 2;
    CHECK(!sample::valid_receipt(p, got));
    row_sample[0] = 11;
    sample::walk(p, row_sample, got);
    CHECK(!got.count && !sample::valid_receipt(p, got));
}

int main() {
    check_sampling();
    check_guards();
    std::puts("38k-next sampling stages, RNG, penalties and tree receipts passed");
}
