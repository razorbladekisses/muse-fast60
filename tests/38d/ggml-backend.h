#pragma once
#include <cstddef>
struct pool_buffer {};
using ggml_backend_buffer_type_t = const char *;
inline ggml_backend_buffer_type_t ggml_backend_buffer_get_type(const pool_buffer *) { return "CUDA0_Mapped_KV"; }
inline const char * ggml_backend_buft_name(ggml_backend_buffer_type_t t) { return t; }
enum ggml_type { GGML_TYPE_Q4_0, GGML_TYPE_Q8_0 };
struct ggml_tensor {
    void * data = nullptr;
    pool_buffer * buffer = nullptr;
    ggml_tensor * view_src = nullptr;
    size_t view_offs = 0;
    int ne[4] = {};
    size_t nb[4] = {};
    ggml_type type = GGML_TYPE_Q4_0;
};
