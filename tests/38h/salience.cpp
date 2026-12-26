#include "muse-38h-salience.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>

using muse38h::salience::detector;
using muse38h::salience::observation;

namespace {
void require(bool ok, const char *message) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}

observation probabilities(float actual, float best, float second) {
    return {std::log(actual), std::log(best), std::log(second)};
}
} // namespace

int main() {
    const observation predictable = probabilities(0.93f, 0.93f, 0.03f);
    const observation fork = probabilities(0.44f, 0.50f, 0.44f);
    const observation disconfirmed = probabilities(0.0001f, 0.98f, 0.01f);
    const observation rare = probabilities(0.00001f, 0.27f, 0.13f);
    const observation diffuse = probabilities(0.000001f, 0.001f, 0.00095f);

    detector score;
    require(score.observe(0, 10, rare) > 0.8f, "Cold start suppressed a rare token");
    score.reset();
    require(score.observe(0, 1, predictable) < 0.1f, "Boilerplate scored high");
    require(score.observe(32, 2, fork) > 0.75f, "Missed concentrated alternatives");
    require(score.observe(96, 3, disconfirmed) > 0.8f, "Missed a confidently wrong prediction");
    require(score.observe(129, 4, diffuse) < 0.05f, "Diffuse noise scored high");

    const float first = score.observe(256, 6, rare);
    const float repeated = score.observe(288, 6, rare);
    require(first > 0.8f && repeated < first * 0.8f, "Repeat penalty missing");
    require(score.observe(1400, 6, rare) > repeated, "Repeat penalty did not expire");

    detector control = score;
    require(score.observe(2304, 8, {}) == 0.0f, "Missing data scored high");
    require(score.observe(2368, 9, probabilities(0.7f, 0.5f, 0.4f)) == 0.0f,
            "A token exceeded the supplied maximum probability");
    require(score.observe(2432, 9, probabilities(0.9f, 0.9f, 0.2f)) == 0.0f,
            "Top-two mass exceeded one");
    require(score.observe(2496, 9, probabilities(0.2f, 0.6f, 0.3f)) == 0.0f,
            "Actual token and top-two mass exceeded one");
    require(score.observe(2560, 9, probabilities(0.30f, 0.50f, 0.20f)) == 0.0f,
            "Actual probability cannot lie between top two");
    require(score.observe(1400, 12, fork) == 0.0f, "Duplicate position updated state");
    require(score.observe(1300, 11, fork) == 0.0f, "Out-of-order position updated state");
    require(score.observe(1450, 10, rare) == control.observe(1450, 10, rare), "Invalid data changed state");

    detector fresh;
    require(score.observe(10000, 4, disconfirmed) == fresh.observe(10000, 4, disconfirmed),
            "A large gap carried forward stale baselines");
    require(score.observe(10001, 4, disconfirmed) < 0.8f, "A repeated token was not discounted");
    score.reset();
    require(score.observe(0, 4, disconfirmed) > 0.8f, "Reset retained request state");

    // A stream of moderately unlikely continuations should calibrate both
    // baselines, while a following outlier still receives a high score.
    detector adapted;
    const observation ambient = probabilities(0.0015f, 0.23f, 0.15f);
    const float uncalibrated = adapted.observe(0, 1000, ambient);
    float stable = uncalibrated;
    int64_t position = 0;
    for (int i = 1; i < 100; ++i) {
        position += i % 3 == 0 ? 17 : 71;
        stable = adapted.observe(position, 1000 + i, ambient);
        require(std::isfinite(stable) && stable >= 0.0f && stable <= 1.0f, "Score outside its range");
    }
    require(stable < uncalibrated && stable < 0.05f, "Baseline failed to learn sustained surprise");
    require(adapted.observe(position + 32, 1950, rare) > 0.65f, "Calibration masked a new outlier");

    std::puts("38h salience tests passed");
}
