#include "common.cuh"
#include "muse-observe.cuh"

#include <cmath>
#include <cstdio>
#include <limits>
#include <cstring>
#include <vector>

void ggml_cuda_error(const char * stmt, const char * func, const char * file, int line, const char * msg) {
    std::fprintf(stderr, "%s:%d in %s: %s failed with %s\n", file, line, func, stmt, msg);
    std::exit(1);
}

template<typename T>
T * managed(int64_t count) {
    T * p = nullptr;
    CUDA_CHECK(cudaMallocManaged(&p, count*sizeof(T)));
    return p;
}

static void test(int width, int query_heads, int kv_heads, int count, ggml_type type, float bias, float cap) {
    constexpr int pages = 4;
    constexpr int rows = pages*muse_observe::page_rows;
    constexpr int start_query = 2;
    const int group = query_heads/kv_heads;
    const int used_columns = query_heads*count;
    const int all_queries = count+start_query;
    const int k_stride = type == GGML_TYPE_F16 ? 2*width : (type == GGML_TYPE_Q4_0 ? 18 : 34)*(width/32);
    float * q = managed<float>(size_t(all_queries)*query_heads*width);
    char * k = managed<char>(size_t(rows)*kv_heads*k_stride);
    half * mask = managed<half>(all_queries*rows);
    float * mass = managed<float>(pages);
    float * lse = managed<float>(used_columns*pages);
    float * totals = managed<float>(used_columns);
    const int tiles = (group*count+muse_observe::matrix-1)/muse_observe::matrix;
    const int padded = tiles*muse_observe::matrix;
    half * q_scaled = managed<half>(kv_heads*padded*width);

    for (int token=0; token<all_queries; ++token) {
        for (int head=0; head<query_heads; ++head) {
            for (int d=0; d<width; ++d) {
                q[(token*query_heads+head)*width+d] =
                    (float((token*17+head*13+d*11+(token+1)*head*d/7)%29)-14)/16;
            }
        }
        for (int row=0; row<rows; ++row) {
            const bool suppressed = token == 2 || row > 960+token || (row%43 < token);
            mask[token*rows+row] = __float2half_rn(
                suppressed ? -std::numeric_limits<float>::infinity() : -float((row+token)%13)/16);
        }
    }

    auto value = [width](int row, int h, int d, ggml_type quant) {
        const int seed = row*7 + h*31 + d*5 + (row/19+1)*h*d/11 +
            ((row / muse_observe::page_rows) * (d+1) / 7);
        if (quant == GGML_TYPE_Q4_0) return float(seed%16-8)/8;
        if (quant == GGML_TYPE_Q8_0) return float(seed%256-128)/128;
        return float(seed%32-16)/16;
    };
    for (int row=0; row<rows; ++row) {
        for (int h=0; h<kv_heads; ++h) {
            char * out = k + (row*kv_heads+h)*k_stride;
            if (type == GGML_TYPE_F16) {
                for (int d=0; d<width; ++d) reinterpret_cast<half *>(out)[d] = __float2half_rn(value(row,h,d,type));
            } else if (type == GGML_TYPE_Q4_0) {
                for (int block=0; block<width/32; ++block) {
                    auto & quant = reinterpret_cast<muse_kv_block<16> *>(out)[block];
                    quant.d = __float2half_rn(1.0f/8);
                    auto * bytes = reinterpret_cast<uint8_t *>(quant.words);
                    for (int d=0; d<16; ++d) {
                        const int lo = int(value(row,h,32*block+d,type)*8)+8;
                        const int hi = int(value(row,h,32*block+16+d,type)*8)+8;
                        bytes[d] = uint8_t((hi << 4) | lo);
                    }
                }
            } else {
                for (int block=0; block<width/32; ++block) {
                    auto & quant = reinterpret_cast<muse_kv_block<32> *>(out)[block];
                    quant.d = __float2half_rn(1.0f/128);
                    auto * bytes = reinterpret_cast<int8_t *>(quant.words);
                    for (int d=0; d<32; ++d) bytes[d] = int8_t(value(row,h,32*block+d,type)*128);
                }
            }
        }
    }
    muse_observe::layout a = {};
    a.q = reinterpret_cast<const char *>(q);
    a.k = k;
    a.mask = mask;
    a.query_stride = query_heads*width*sizeof(float);
    a.query_head_stride = width*sizeof(float);
    a.key_stride = k_stride*kv_heads;
    a.key_head_stride = k_stride;
    a.mask_stride = rows;
    a.query_start = start_query;
    a.queries = count;
    a.heads_per_group = group;
    a.tiles = tiles;
    a.pages = pages;
    a.scale = cap == 0.0f ? 0.125f : 0.125f/cap;
    a.softcap = cap;
    a.max_bias = bias;
    a.heads_pow2 = 1;
    while (2*a.heads_pow2 <= query_heads) a.heads_pow2 *= 2;
    a.base0 = std::exp2(-bias/a.heads_pow2);
    a.base1 = std::exp2(-(bias/2)/a.heads_pow2);
    const auto stream = cudaStream_t(0);

    float reference[pages] = {};
    float peak[pages] = {};
    for (int qi=start_query; qi<all_queries; ++qi) {
        for (int head=0; head<query_heads; ++head) {
            const float slope = bias == 0 ? 1.0f : head < a.heads_pow2 ? std::pow(a.base0,head+1) :
                    std::pow(a.base1,2*(head-a.heads_pow2)+1);
            double subtotal[pages] = {};
            double total = 0.0;
            for (int row=0; row<rows; ++row) {
                const float m = __half2float(mask[qi*rows+row]);
                if (!std::isfinite(m)) continue;
                const float * query = q+(qi*query_heads+head)*width;
                double logit = 0;
                for (int d=0; d<width; ++d) logit += double(query[d]*a.scale)*value(row,head/group,d,type);
                if (cap != 0.0f) logit = cap*std::tanh(logit);
                const double weight = std::exp(logit+slope*m);
                subtotal[row/muse_observe::page_rows] += weight;
                total += weight;
            }
            if (total > 0) {
                for (int p=0; p<pages; ++p) {
                    const float expected = float(subtotal[p]/total);
                    reference[p] += expected/used_columns;
                    peak[p] = std::max(peak[p], expected);
                }
            }
        }
    }

    muse_observe::prepare<<<dim3(padded, kv_heads),128,0,stream>>>(q_scaled,a,width);
    switch (width) {
        case 64:  muse_observe::launch<64>(a,type,kv_heads,q_scaled,lse,stream); break;
        case 96:  muse_observe::launch<96>(a,type,kv_heads,q_scaled,lse,stream); break;
        case 128: muse_observe::launch<128>(a,type,kv_heads,q_scaled,lse,stream); break;
        case 256: muse_observe::launch<256>(a,type,kv_heads,q_scaled,lse,stream); break;
        default: std::abort();
    }
    // Test per-partition strips where a page spans multiple transfers,
    // as well as the contiguous and rotating planners. Compare all log
    // normalizers before reducing them to one score per page.
    if (width == 128 && type != GGML_TYPE_F16) {
        const int pitch = kv_heads*k_stride;
        const size_t bytes = size_t(used_columns)*pages*sizeof(float);
        char * packed = managed<char>(rows*pitch);
        float * observed = managed<float>(used_columns*pages);
        ggml_tensor key = {};
        key.type = type;
        key.ne[2] = kv_heads;
        constexpr int tile = 64;
        constexpr int ntiles = rows/tile;
        for (int parts : {1, 2, 3, 5, -1}) {
            const int split = std::max(1, parts);
            const int height = parts==1 ? rows : (parts==2 ? 192 : parts==3 ? 128 : parts==5 ? 64 : 192);
            const int passes = ((ntiles+split-1)/split*tile + height-1)/height;
            muse_observe::stage_job job{a, &key, q_scaled, observed};
            muse_observe::scope bind(&job);
            CUDA_CHECK(cudaMemsetAsync(observed, 0xff, bytes, stream));
            for (int j=0; j<passes; ++j) {
                CUDA_CHECK(cudaMemsetAsync(packed, 0xcc, rows*pitch, stream));
                for (int part=0; part<split; ++part) {
                    const int first=part*ntiles/split*tile+j*height;
                    const int last=std::min(first+height,(part+1)*ntiles/split*tile);
                    if (first<last) {
                        CUDA_CHECK(cudaMemcpyAsync(packed+part*height*pitch,k+first*pitch,(last-first)*pitch,
                                                   cudaMemcpyDefault,stream));
                    }
                }
                muse_observe::stage(&key, {packed,parts,j,height,tile}, passes, stream);
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            if (!job.finished || std::memcmp(observed,lse,bytes)!=0) {
                std::fprintf(stderr,"Staged scorer mismatch: parts=%d, type=%d\n", parts, type);
                std::exit(1);
            }
        }
        CUDA_CHECK(cudaFree(packed));
        CUDA_CHECK(cudaFree(observed));
        std::printf("Staged scorer bitwise equal, type=%d planners=5\n",type);
    }
    muse_observe::normalizer<<<used_columns,256,0,stream>>>(lse,totals,pages);
    float max_error = 0.0f;
    for (bool use_peak : {false, true}) {
        CUDA_CHECK(cudaMemsetAsync(mass, 0, sizeof(float)*pages, stream));
        if (use_peak) {
            muse_observe::add_mass<true><<<1,128,0,stream>>>(mass,lse,totals,used_columns,pages);
        } else {
            muse_observe::add_mass<false><<<1,128,0,stream>>>(mass,lse,totals,used_columns,pages);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        for (int p=0; p<pages; ++p) {
            const float target = use_peak ? peak[p] : reference[p];
            const float err = std::abs(mass[p]-target);
            max_error = std::max(max_error, err);
            if (!(err <= 0.00003f)) {
                std::fprintf(stderr, "width=%d %d/%d GQA peak=%d page=%d saw %.8g, expected %.8g\n",
                             width, query_heads, kv_heads, use_peak, p, mass[p], target);
                std::exit(1);
            }
        }
    }
    std::printf("width=%d type=%d %d/%d GQA rows=%d max_error=%.6g\n", width, type,
                query_heads, kv_heads, count, max_error);
    for (void * p : {static_cast<void *>(q), static_cast<void *>(k), static_cast<void *>(mask),
                    static_cast<void *>(mass), static_cast<void *>(lse), static_cast<void *>(totals),
                    static_cast<void *>(q_scaled)}) CUDA_CHECK(cudaFree(p));
}

int main() {
    test(128,32,2,8,GGML_TYPE_Q4_0,0.0f,0.0f);
    test(128,32,2,8,GGML_TYPE_Q8_0,0.0f,0.0f);
    test(64,16,8,7,GGML_TYPE_Q8_0,8.0f,2.0f);
    test(96,9,3,5,GGML_TYPE_Q4_0,1.0f,0.0f);
    test(256,16,4,8,GGML_TYPE_Q8_0,0.0f,0.0f);
    test(256,8,8,3,GGML_TYPE_F16,0.0f,2.0f);
    return 0;
}

