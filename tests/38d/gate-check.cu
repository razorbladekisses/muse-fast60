#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cstring>
#include "muse-iq2.cuh"
#define MUSE_GATE_FIXTURE
#include "muse-gate-up.cuh"

namespace {
constexpr int input_dim = 6656;
constexpr int output_dim = 19968;
constexpr int rows = output_dim/16;
constexpr int groups = input_dim/256;
constexpr size_t activation_words = groups * 576;

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}
template<class T>
T * allocate(size_t elements) {
    T * ptr = nullptr;
    check(cudaMalloc(&ptr, elements*sizeof(T)));
    return ptr;
}
template<class T>
void compare(const char * label, const T * d0, const T * d1, size_t elements) {
    std::vector<T> x(elements), y(elements);
    check(cudaMemcpy(x.data(),d0,elements*sizeof(T),cudaMemcpyDeviceToHost));
    check(cudaMemcpy(y.data(),d1,elements*sizeof(T),cudaMemcpyDeviceToHost));
    if (std::memcmp(x.data(),y.data(),elements*sizeof(T))) {
        std::fprintf(stderr,"%s differs\n",label);
        std::exit(2);
    }
}
uint32_t next(uint32_t & seed) {
    seed = seed * 1664525u + 1013904223u;
    return seed;
}
template<int Kind>
uint32_t * weights(uint32_t seed) {
    constexpr int words = Kind==3 ? 440 : Kind==5 ? 328 : 392;
    std::vector<uint32_t> w(words*rows*groups);
    for (size_t i=0;i<w.size();++i) {
        w[i]=i%words<8 ? 0x2c002c00u : next(seed);
    }
    auto * device = allocate<uint32_t>(w.size());
    check(cudaMemcpy(device,w.data(),w.size()*sizeof(uint32_t),cudaMemcpyHostToDevice));
    return device;
}
template<int Kind>
void project(const uint32_t * w,const uint32_t * x,float * y,int n) {
    if constexpr (Kind==3) muse_iq::iq3<2,1,1,true><<<rows,64>>>(w,x,y,input_dim,n,output_dim);
    if constexpr (Kind==5) muse_iq::iq2mma<2,1,14,true><<<rows,64>>>(w,x,y,input_dim,n,output_dim);
    if constexpr (Kind==7) muse_iq::ixx<2,1,0,true><<<rows,64>>>(w,x,y,input_dim,n,output_dim);
}
template<int A,int B>
void compare_pair(const uint32_t * w0,const uint32_t * w1, const uint32_t * p,const uint32_t * px,
                  const uint32_t * dual, float * y0,float * y1,float * expected,int n) {
    muse_iq::gate_up_mixed<A,B><<<dim3(rows,1,2),64>>>(
        w0,w1,dual+(A==7 ? activation_words : 0),dual+(B==7 ? activation_words : 0),y0,y1,n);
    project<A>(w0,A==7 ? px : p,expected,n);
    compare("first projection",y0,expected,size_t(n)*output_dim);
    project<B>(w1,B==7 ? px : p,expected,n);
    compare("second projection",y1,expected,size_t(n)*output_dim);
}
__global__ void standalone_swiglu(const float * gate, const float * up, float * dst, int count) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<count) dst[i]=(gate[i]/(1.0f+expf(-gate[i])))*up[i];
}
void compare_swiglu() {
    constexpr int k = output_dim;
    constexpr int kg = k/256;
    constexpr int max_tokens = 16;
    std::vector<float> v(2*max_tokens*k);
    uint32_t seed=1379;
    for (auto & value : v) value=float(int(next(seed) >> 16)-32768)/8192.f;
    auto * g=allocate<float>(v.size());
    auto * up=g+max_tokens*k;
    auto * product=allocate<float>(max_tokens*k);
    constexpr int panel_max = 2*kg*576;
    auto * ordinary=allocate<uint32_t>(panel_max);
    auto * fused=allocate<uint32_t>(panel_max);
    check(cudaMemcpy(g,v.data(),v.size()*sizeof(float),cudaMemcpyHostToDevice));
    for (int n : {2,7,8,9,15,16}) {
        const int stride = n>8 ? 16 : 8;
        const int count = n*k;
        const int words = stride/8*kg*576;
        standalone_swiglu<<<(count+255)/256,256>>>(g,up,product,count);
        muse_iq::act<float><<<dim3(stride,kg),64>>>(product,ordinary,k,n,k);
        muse_iq::act<float,false,false,true><<<dim3(stride,kg),64>>>(g,fused,k,n,k,up);
        compare("SwiGLU packed activation",ordinary,fused,words);
    }
    check(cudaFree(g));check(cudaFree(product));check(cudaFree(ordinary));check(cudaFree(fused));
    std::printf("SwiGLU packed activations passed widths 2, 7, 8, 9, 15 and 16\n");
}
}
int main() {
    compare_swiglu();
    std::vector<float> x(8*input_dim);
    uint32_t seed=2098;
    for (auto & value : x) value=float(int(next(seed) >> 16)-32768)/32768.f;
    auto * dx=allocate<float>(x.size());
    check(cudaMemcpy(dx,x.data(),x.size()*sizeof(float),cudaMemcpyHostToDevice));
    auto * p=allocate<uint32_t>(activation_words), * px=allocate<uint32_t>(activation_words);
    auto * dual=allocate<uint32_t>(2*activation_words);
    auto * w3=weights<3>(3), * w5=weights<5>(5), * w7=weights<7>(7), * w7b=weights<7>(71);
    auto * y0=allocate<float>(8*output_dim), * y1=allocate<float>(8*output_dim);
    auto * expected=allocate<float>(8*output_dim);
    for (int n : {2,7,8}) {
        muse_iq::act<float><<<dim3(8,groups),64>>>(dx,p,input_dim,n,input_dim);
        muse_iq::act<float,false,true><<<dim3(8,groups),64>>>(dx,px,input_dim,n,input_dim);
        muse_iq::act<float,false,false,false,false,true><<<dim3(8,groups),64>>>(
            dx,dual,input_dim,n,input_dim,nullptr,dual+activation_words);
        compare("ordinary activation",p,dual,activation_words);
        compare("IQ3_XXS activation",px,dual+activation_words,activation_words);
        compare_pair<3,5>(w3,w5,p,px,dual,y0,y1,expected,n);
        compare_pair<3,7>(w3,w7,p,px,dual,y0,y1,expected,n);
        compare_pair<5,7>(w5,w7,p,px,dual,y0,y1,expected,n);
        compare_pair<7,7>(w7,w7b,p,px,dual,y0,y1,expected,n);
        std::printf("%d columns passed all four packed pairs\n",n);
    }
    for (void * ptr : {static_cast<void *>(w3),static_cast<void *>(w5),static_cast<void *>(w7),static_cast<void *>(w7b),
                       static_cast<void *>(p),static_cast<void *>(px),static_cast<void *>(dual),
                       static_cast<void *>(dx),static_cast<void *>(y0),static_cast<void *>(y1),static_cast<void *>(expected)}) check(cudaFree(ptr));
}
