// No CUDA, tokenizer or model required.
#include "dense-refresh.h"

#include <cassert>
#include <cstdint>
#include <vector>

using dense_refresh::policy;
using ids = std::vector<int32_t>;

static ids fixture(bool varied = true, int shift = 0) {
    ids doc;
    for (int i = 0; i < 16; ++i) {
        doc.insert(doc.end(), {101, 102, 300+i, 88, 89, 91, 1000+(varied ? i : 0), 90});
    }
    doc.insert(doc.end(), 128-12, 92);
    for (int k : {2, 4, 6, 8}) doc.insert(doc.end(), {101, 102, 300+k});
    for (auto & t : doc) t += shift;
    return doc;
}

static void echo(ids & doc, int n, int at, int k, int shift = 0) {
    doc.resize(n + at - 6, -2);
    for (int t : {101, 102, 300+k, 88, 89, 91}) doc.push_back(t + shift);
}

int main() {
    // The pieces after the first are identical in all records. Check all
    // supported key widths with one-row and wide verification batches.
    for (int width = 3; width <= 8; ++width) {
        ids doc;
        for (int i = 0; i < 16; ++i) {
            doc.insert(doc.end(), {70, 71, 300+i});
            for (int j = 1; j < width; ++j) doc.push_back(10+j);
            doc.insert(doc.end(), {88, 89, 91, 1000+i});
        }
        const int at = 4*(width+6) + 2;
        const int value = at + width + 3;
        const ids copy(doc.begin() + at, doc.begin() + value);
        doc.insert(doc.end(), 128-width, 92);
        doc.insert(doc.end(), copy.begin(), copy.begin() + width);
        const int n = int(doc.size());
        doc.insert(doc.end(), copy.begin(), copy.end());
        policy p;
        assert(!p.next(1, doc.data(), n, 128, width+2, 64));
        for (int batch : {1, 4, 8, 16, 64}) {
            const auto d = p.next(1, doc.data(), n, 128, width+3, batch);
            assert(d && d.boundary == value-1 && !d.ahead);
        }
        const auto & a = p.anchors();
        assert(std::find(a.begin(), a.end(), at) != a.end());
        assert(std::find(a.begin(), a.end(), value) != a.end());
        std::fill(doc.begin(), doc.end(), 99);
        assert(!p.next(2, doc.data(), n, 128, width+3, 1));
        assert(p.anchors().empty() && p.count() == 0);
    }
    for (int shift : {0, 103031}) {
        ids doc = fixture(true, shift);
        const int n = int(doc.size());
        echo(doc, n, 40, 2, shift);
        policy p;
        assert(!p.next(0, doc.data(), n, 128, 40, 8));
        assert(!p.next(1, nullptr, n, 128, 40, 8));
        assert(!p.next(1, doc.data(), n, 128, 0, 8));
        assert(!p.next(1, doc.data(), n, 128, 40, 65));
        assert(!p.next(1, doc.data(), n, 128, 37, 8)); // only echoed the key
        assert(p.anchors().size() == 8);
        for (int k : {2, 4, 6, 8}) {
            for (int offset : {8*k, 8*k+6}) {
                assert(std::find(p.anchors().begin(), p.anchors().end(), offset) != p.anchors().end());
            }
        }
        assert(!p.next(1, doc.data(), n, 128, 38, 2, true)); // value out of reach
        // Even when the draft could cross the boundary, normal decode
        // waits for the complete prefix. Only the early control can lead.
        assert(!p.next(1, doc.data(), n, 128, 38, 8));
        assert(!p.next(1, doc.data(), n, 128, 39, 16));
        auto at_value = p.next(1, doc.data(), n, 128, 40, 8);
        assert(at_value && at_value.ahead == 0);
        auto d = p.next(1, doc.data(), n, 128, 38, 8, true);
        assert(d && d.ahead == 2);
        // Proposals may be present after the committed suffix. Poisoning them
        // must not alter the decision. An unsuccessful attempt is retryable.
        doc[n+38] = -7;
        doc[n+39] = -9;
        auto retry = p.next(1, doc.data(), n, 128, 38, 8, true);
        assert(retry && retry.boundary == d.boundary);
        p.applied(retry);
        echo(doc, n, 40, 2, shift);
        assert(!p.next(1, doc.data(), n, 128, 40, 8));
        echo(doc, n, 62, 2, shift);
        assert(!p.next(1, doc.data(), n, 128, 62, 8)); // same field
        echo(doc, n, 75, 4, shift);
        auto second = p.next(1, doc.data(), n, 128, 75, 8);
        assert(second);
        p.applied(second);
        echo(doc, n, 128, 6, shift);
        assert(!p.next(1, doc.data(), n, 128, 128, 8));
        echo(doc, n, 166, 6, shift);
        assert(p.next(1, doc.data(), n, 128, 166, 8)); // window expired
        assert(p.next(1, doc.data(), n, 128, 75, 8)); // rewind
        echo(doc, n, 192, 6, shift);
        assert(!p.next(2, doc.data(), n, 128, 191, 1));
        auto direct = p.next(2, doc.data(), n, 128, 192, 1);
        assert(direct && !direct.ahead);
        p.applied(direct);
        assert(p.next(3, doc.data(), n, 128, 192, 1)); // new request
        echo(doc, n, 200, 5, shift);
        assert(!p.next(3, doc.data(), n, 128, 200, 16)); // unrelated key
        doc = fixture(false, shift);
        echo(doc, n, 40, 2, shift);
        assert(!p.next(4, doc.data(), n, 128, 40, 8)); // no competing continuation
        std::fill(doc.begin()+n-64, doc.begin()+n, 88+shift);
        assert(!p.next(5, doc.data(), n, 128, 40, 8));
        assert(p.count() == 0);
        assert(p.anchors().empty());
    }
}
