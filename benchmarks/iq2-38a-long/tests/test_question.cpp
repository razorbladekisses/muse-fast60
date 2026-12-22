#include "muse-question.h"
#include <cassert>
#include <cstdio>
#include <cstdint>

// Visit the entire prompt, including restarts with only part of its tail
// left to process. Count all rows and ensure no chunk crosses the boundary.
static void verify(int32_t length, int32_t cached, int32_t batch, int32_t retry) {
    int32_t n = cached;
    int32_t full = 0;
    const int32_t trigger = std::max(0, length - muse_question::tail);
    while (n < length) {
        const int32_t end = std::min(length,n+batch);
        while (n < end) {
            const int32_t requested = std::min(end - n, retry);
            const int32_t part = muse_question::chunk(requested, length-n);
            assert(part > 0 && part <= requested);
            if (n >= trigger) {
                assert(part <= 8);
                full += part;
            } else {
                assert(n+part <= trigger);
                assert(part == std::min(requested,trigger-n));
            }
            n += part;
        }
    }
    assert(n == length);
    assert(full == std::min(length-cached,128));
}
int main() {
    int count=0;
    for (const int batch : {1,7,8,9,32,63,64,127,128,129,256,1024}) {
        for (const int retry : {1,7,8,9,32,63,64,128,512}) {
            for (int left=1;left<=385;++left) {
                verify(88181+left,88181,batch,retry);
                ++count;
            }
        }
    }
    for (int length : {65537,88181,88205,262144,524288,1048320,1048576}) {
        verify(length,0,128,128);
        ++count;
    }
    assert(muse_question::chunk(32,-1)==32);
    assert(muse_question::chunk(0,128)==0);
    std::printf("Question boundary tests passed, %d schedules.\n",count);
}
