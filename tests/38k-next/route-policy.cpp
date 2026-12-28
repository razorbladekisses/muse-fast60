#include "muse-38kn-selection.h"

#include <cassert>
#include <cstdio>

using muse38kn_selection::cycle;
using muse38kn_selection::fingerprint;
using muse38kn_selection::ready;
using muse38kn_selection::valid_id;

int main() {
    float evidence = 0.f, new_evidence = 0.f, values = 0.f;
    int stream = 0, other_stream = 0;
    fingerprint key{42, 5, 11, &evidence, &values, &stream, 1024, 16, 32, 96, 36, 992, 8};
    cycle saved{};
    assert(!saved.next(key, 16));
    assert(saved.next(key, 24) == 8);
    assert(!saved.next(key, 24));
    assert(!saved.next(key, 40 + 1));
    assert(!saved.next(key, 20));
    auto changed = key;
    changed.evidence = &new_evidence;
    assert(!saved.next(changed, 21));
    changed = key;
    changed.stream = &other_stream;
    assert(!saved.next(changed, 22));
    changed.evidence_epoch++;
    assert(!saved.next(changed, 26));
    changed.refresh_epoch++;
    assert(!saved.next(changed, 27));
    changed.request++;
    assert(!saved.next(changed, 28));
    changed.batch = 16;
    assert(!saved.next(changed, 36));
    changed.take = 128;
    assert(!saved.next(changed, 40));
    changed.evidence_stop--;
    assert(!saved.next(changed, 41));
    changed.sinks++;
    assert(!saved.next(changed, 42));
    changed.recent--;
    assert(!saved.next(changed, 43));
    changed.pages++;
    assert(!saved.next(changed, 45));
    assert(saved.next(changed, 46) == 1);
    saved.dirty((changed.pages - changed.recent)*256, 16, 256);
    assert(saved.next(changed, 48) == 2);
    saved.dirty((changed.pages - changed.recent)*256 - 1, 1, 256);
    assert(!saved.next(changed, 49));
    saved.dirty(0, -1, 256);
    assert(!saved.next(changed, 50));
    saved.reset();
    assert(!saved.next(changed, 51));

    assert(ready(true, true, false, 0, 2008, 2000, 1900, 2048));
    assert(!ready(false, true, false, 0, 2008, 2000, 1900, 2048));
    assert(!ready(true, false, false, 0, 2008, 2000, 1900, 2048));
    assert(!ready(true, true, true, 0, 2008, 2000, 1900, 2048));
    assert(!ready(true, true, false, 1, 2008, 2000, 1900, 2048));
    assert(!ready(true, true, false, 0, 1888, 1880, 1900, 2048));
    assert(!ready(true, true, false, 0, 2048, 2040, 1900, 2048));
    assert(!ready(true, true, false, 0, 2008, 1990, 1900, 2048));
    assert(!ready(true, true, false, 0, 2000, 2000, 1900, 2048));

    assert(valid_id(0, 0, -1, 1024, 96, 16, 32));
    assert(!valid_id(0, 1, -1, 1024, 96, 16, 32));
    assert(valid_id(64, 992, 991, 1024, 96, 16, 32));
    assert(!valid_id(64, 991, 990, 1024, 96, 16, 32));
    assert(!valid_id(95, 1024, 1023, 1024, 96, 16, 32));
    assert(!valid_id(25, 40, 40, 1024, 96, 16, 32));
    std::puts("38k-next selection eligibility and invalidation passed");
}
