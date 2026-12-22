#include "dense-attention-policy.h"
#include <cassert>
using namespace dense_attention;
int main() {
    config c;
    schedule controller;
    assert(!controller.next(c, 0, -1, 0, 0).request);
    assert(!controller.next(c, 1, 128, 0, 8).observe);
    assert(controller.next(c, 1, 48, 0, 8).observe);
    assert(controller.next(c, 1, 1, 0, 1).observe);
    assert(!controller.next(c, 1, -1, 1, 8).sparse());
    assert(controller.next(c, 1, -1, 9, 8).rows == c.rows);
    assert(controller.next(c, 1, -1, 14, 16).sparse());
    assert(!controller.next(c, 1, -1, 15, 65).sparse());
    assert(controller.next(c, 1, -1, 129, 8).refresh);
    assert(controller.next(c, 1, -1, 134, 8).sparse());
    assert(!controller.next(c, 2, -1, 1, 4).refresh);
    for (int g=2; g<=9; ++g) controller.next(c, 2, -1, g, 4);
    assert(controller.next(c, 2, -1, 10, 4).rows==c.wide);
    assert(controller.next(c, 2, -1, 65, 4).refresh);
    for (int g=69; g<105; g+=4) controller.next(c, 2, -1, g, 8);
    assert(controller.next(c, 2, -1, 107, 8).rows==c.rows);
    schedule single;
    for (int i=1; i<128; ++i) {
        const auto s = single.next(c, 42, -1, i, 1);
        assert(!s.refresh && (i <= c.initial || s.rows == c.rows));
    }
    assert(single.next(c, 42, -1, 128, 1).refresh);
    assert(single.next(c, 43, -1, 9, 1).rows == c.rows);
    c.interval=0;
    assert(!controller.next(c, 2, -1, 4096, 8).refresh);
}

