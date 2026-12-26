#include "muse-38g-recovery.h"
#include "muse-38g.h"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <vector>

struct entry { int32_t id; float logit; };
struct candidates { entry * data; size_t size; bool sorted; };

int main(int argc, char ** argv) {
    assert(argc == 2);
    const bool enabled = std::string(argv[1]) == "on";
    assert(enabled == muse38g::enabled("MUSE_38G_RECOVERY"));
    // The saved 38f prose output at 1M repeatedly emitted _step (29037).
    // No model output, prompt text or logits are needed to reproduce the cycle.
    muse38g::recovery r;
    for (int i = 0; i < 11; ++i) r.accept(29037, "_step", false);
    assert(!r.pending());
    r.accept(29037, "_step", false);
    assert(r.pending() && r.take() == 29037);
    assert(!r.pending() && r.corrections == 1 && r.take() == -1);
    for (int i = 0; i < 23; ++i) r.accept(29037, "_step", false);
    assert(!r.pending());
    r.accept(29037, "_step", false);
    assert(r.pending());
    r.accept(14601, "_max", false);
    assert(!r.pending());
    // A later row in one committed tree can break an apparent loop.
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 32; ++j) r.accept(100+j, "word", false);
    }
    assert(r.pending() && r.period == 32 && r.take() == 100);
    for (int i = 0; i < 400; ++i) r.accept(2, "  ", false);
    assert(!r.pending());
    for (int i = 0; i < 400; ++i) r.accept(i%3, i%3 == 0 ? "}" : ";\n", false);
    assert(!r.pending());
    r = {};
    for (int i = 0; i < 100; ++i) {
        for (int j = 0; j < 6; ++j) r.accept(j, "cache", false);
        r.accept(1000+i, std::to_string(i), false);
        assert(!r.pending());
    }
    for (int i = 0; i < 12; ++i) r.accept(17, "word", false);
    assert(r.pending());
    r.accept(1, "<eos>", true);
    assert(!r.pending());
    r = {};
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 48; ++j) r.accept(17, "word", false);
        assert(r.take() == 17);
    }
    for (int i = 0; i < 100; ++i) r.accept(17, "word", false);
    assert(!r.pending() && r.corrections == 8);

    entry logits[] = {{29037, 4.f}, {10, 3.f}, {31, 2.f}};
    candidates a{logits, 3, true};
    assert(!muse38g::skip_cycle(a, 9999) && a.sorted);
    assert(muse38g::skip_cycle(a, 29037) && !a.sorted);
    assert(logits[0].logit == -INFINITY && logits[1].logit == 3.f && logits[2].logit == 2.f);
    candidates forced{logits, 2, true};
    assert(!muse38g::skip_cycle(forced, 10) && forced.sorted);
    assert(!muse38g::skip_cycle(forced, 29037));
    candidates empty{nullptr, 0, false};
    assert(!muse38g::skip_cycle(empty, 1));
    std::puts("Repetition detector, private sampler row, pressure cap and flag isolation passed");
}
