#include "kernel.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

using namespace muse_verify;
static void expect(bool ok, const char * label) {
    if (!ok) {
        std::fprintf(stderr, "Failed: %s\n", label);
        std::exit(1);
    }
}
static void check(cudaError_t status) {
    expect(status == cudaSuccess, cudaGetErrorString(status));
}
int main() {
    tree plan{};
    plan.size = max_rows;
    plan.compact = true;
    plan.parent[0] = -1;
    plan.token[0] = 100;
    for (int i=1; i<max_rows; ++i) {
        plan.parent[i] = 0;
        plan.token[i] = 100+i;
    }
    plan.parent[31] = 30;

    const size_t stride = vocabulary + 8;
    std::vector<float> scores(stride*plan.size,-2.0f);
    const auto at = [&](int row,int id) -> float & { return scores[stride*row+id]; };
    at(0,130)=4.0f;
    at(30,131)=4.0f;
    at(31,55)=4.0f;
    at(1,0)=std::numeric_limits<float>::quiet_NaN(); // unused sibling

    float * device_scores=nullptr;
    winner * scratch=nullptr;
    answer * device_answer=nullptr;
    check(cudaMalloc(&device_scores,sizeof(float)*scores.size()));
    check(cudaMalloc(&scratch,sizeof(winner)*partitions*max_rows));
    check(cudaMalloc(&device_answer,sizeof(answer)));
    auto verify = [&] {
        check(cudaMemcpy(device_scores,scores.data(),sizeof(float)*scores.size(),cudaMemcpyHostToDevice));
        check(launch(device_scores,stride,plan,scratch,device_answer,nullptr));
        answer result{};
        check(cudaMemcpy(&result,device_answer,sizeof(answer),cudaMemcpyDeviceToHost));
        return result;
    };
    auto actual=verify();
    expect(validate(plan,actual), "validate device result");
    expect(actual.size==3 && actual.row[1]==30 && actual.row[2]==31 &&
            actual.input[0]==100 && actual.input[1]==130 && actual.input[2]==131 &&
            actual.next_token==55, "compact input, rollback and next token");
    auto tampered=actual;
    tampered.input[1] = 1;
    expect(!validate(plan,tampered),"reject incorrect accepted input");
    tampered = actual;
    tampered.next_token = 56;
    expect(!validate(plan,tampered),"reject incorrect next token");
    at(31,56)=4.0f;
    expect(!validate(plan,verify()),"fallback for on-path ties");
    at(31,56)=std::numeric_limits<float>::infinity();
    expect(!validate(plan,verify()),"fallback for on-path nonfinite values");
    at(31,56)=-2.0f;
    plan.compact=false;
    actual=verify();
    expect(validate(plan,actual) && actual.size==3 && !actual.deferred,"legacy result");
    for (int width : {8, 16, 24, 32}) {
        plan.size=width;
        for (int id : {0, entries_per_block, vocabulary-1}) {
            std::fill(scores.begin(),scores.end(),-2.0f);
            const int selected=width-1;
            plan.parent[selected]=0;
            plan.token[selected]=id;
            at(0,id)=10.0f;
            at(selected,27)=5.0f;
            plan.compact=false;
            const auto legacy=verify();
            plan.compact=true;
            const auto packet=verify();
            expect(validate(plan,packet) && packet.size==2 && packet.row[1]==selected &&
                    packet.input[1]==id && packet.next_token==27 &&
                    packet.size==legacy.size && packet.token[0]==legacy.token[0] &&
                    packet.token[1]==legacy.token[1], "compact and legacy paths agree at all widths");
            plan.token[selected]=100+selected;
        }
    }
    for (int i=1; i<max_rows; ++i) plan.parent[i]=i-1;
    expect(!valid_tree(plan), "reject path past draft depth");
    expect(launch(device_scores,stride,plan,scratch,device_answer,nullptr)==cudaErrorInvalidValue,
            "reject invalid input before launch");
    check(cudaFree(device_answer));
    check(cudaFree(scratch));
    check(cudaFree(device_scores));
    std::puts("Greedy tree GPU commit checks passed");
}
