#include "draft-prefix-index.h"
#include <cassert>
#include <algorithm>
#include <vector>
#include <random>
int main() {
    draft_prefix::index table;
    std::mt19937 rng(33);
    for (int size : {11, 128, 4096, 262016, 1048576}) {
        for (int alphabet : {1, 5, 620, 200000}) {
            std::vector<int32_t> row(size);
            for (auto & t : row) t = int(rng()%alphabet);
            table.reset();
            assert(table.empty());
            table.build(row.data(), row.size());
            for (int trial=0;trial<12;++trial) {
                const int32_t * pattern = row.data()+rng()%(row.size()-3);
                std::vector<int> exact, fast;
                for (int i=size-7;i>=4;--i) {
                    if (std::equal(pattern,pattern+4,row.data()+i-4)) exact.push_back(i);
                }
                for (size_t j=table.first(pattern,pattern[3]);j;j=table.next(j)) {
                    if (std::equal(pattern,pattern+4,row.data()+j-4)) fast.push_back(int(j));
                }
                assert(exact == fast);
            }
        }
    }
}
