#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "muse-38kn-kv-budget.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
constexpr int dim = 128, heads = 32, kv_heads = 2, queries = 8;
constexpr int page = 256, pitch = 144, width = dim * kv_heads, globals = 13;
constexpr int native_rows = 65536, small_rows = native_rows + page, long_rows = 262144 + 4096;
constexpr int signal_row = 2048;
constexpr auto layout = muse38kn_kv::split_prefix(native_rows, 8192);
using mapped_fn = ggml_backend_buffer_type_t (*)(ggml_backend_buffer_type_t);
using transfer_fn = void (*)(ggml_tensor * const *, ggml_tensor * const *, size_t, bool);
using phase_fn = void (*)(uint64_t, int64_t, int64_t, int32_t);
using dirty_fn = void (*)(const void *, int, int, const void *);

template<class Fn> Fn lookup(const char * name) {
    auto * address = ggml_backend_reg_get_proc_address(ggml_backend_cuda_reg(), name);
    assert(address);
    return reinterpret_cast<Fn>(address);
}

void set(const char * key, const char * value) {
#ifdef _WIN32
    assert(_putenv_s(key, value) == 0);
#else
    assert(setenv(key, value, 1) == 0);
#endif
}

void options() {
    set("MUSE_38KN", "1");
    set("MUSE_38KN_MASK", "00c000000"); // 27 and 28
    set("MUSE_38KN_VALIDATE", "1");
    set("MUSE_GPU_PREFIX", "65536");
    set("MUSE_LC_38D_PREFIX", "65536");
    set("MUSE_LC_38D_PREFILL", "1");
    set("MUSE_LC_RECENT", "8192");
    set("MUSE_LC_38C", "1");
    set("MUSE_LC_38C_REUSE", "1");
    set("MUSE_LC_ASYNC", "1");
    set("MUSE_KV_DIRECT", "10");
    set("MUSE_IQ2_1M", "1");
    set("MUSE_HOST_KV", "1");
    set("MUSE_1M_TILE", "64");
    set("MUSE_38G", "1");
    set("MUSE_38G_PREFILL", "1");
    set("MUSE_38F_FASTPP", "1");
    set("MUSE_38F_GSQ", "1");
    set("MUSE_38J", "1");
    set("MUSE_38J_PAGED", "1");
    set("MUSE_PREFIX_CHECK", "1");
}

struct dispatch {
    bool head = false;
    bool recent = false;
    int to_ram = 0;
    int to_gpu = 0;
};

void log(ggml_log_level, const char * text, void * user) {
    auto & actual = *static_cast<dispatch *>(user);
    const char * line = std::strstr(text, "Muse 38k-next dense KV ");
    if (line) {
        int nq = 0, nkv = 0, question = 0, buffers = 0, direct = 0;
        if (std::sscanf(line, "Muse 38k-next dense KV nq=%d nkv=%d question=%d buffers=%d direct=%d",
                &nq, &nkv, &question, &buffers, &direct) == 5 && nq == queries) {
            actual.head |= nkv == small_rows && buffers == 2 && direct >= 2;
            actual.recent |= nkv == long_rows && buffers == 3 && direct >= 1;
        }
    }
    if (std::strstr(text, "Muse prefix transfer to RAM matched all 26 tensor prefixes")) ++actual.to_ram;
    if (std::strstr(text, "Muse prefix transfer to CUDA0 matched all 26 tensor prefixes")) ++actual.to_gpu;
    std::fputs(text, stderr);
}

struct cache {
    ggml_context * ctx;
    ggml_backend_buffer_t buffer;
    std::array<ggml_tensor *, 2 * globals> kv;

    cache(ggml_backend_buffer_type_t type, int rows) : ctx(ggml_init({1u << 20, nullptr, true})) {
        assert(ctx && type);
        for (size_t i = 0; i < kv.size(); ++i) {
            // One pair performs the long attention. Each of the other 24
            // tensors needs exactly the 65,536 rows transferred and checked.
            const int needed = i < 2 ? rows : native_rows;
            kv[i] = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, width, needed);
            ggml_format_name(kv[i], i % 2 ? "cache_v_l%zu" : "cache_k_l%zu", 3 + 4 * (i / 2));
        }
        buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx, type);
        assert(buffer);
        assert(ggml_backend_buffer_get_size(buffer) >=
                (size_t(rows) * 2 + size_t(native_rows) * (kv.size() - 2)) * pitch);
        ggml_backend_buffer_clear(buffer, 0);
    }
    ~cache() {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
    }
    cache(const cache &) = delete;
    cache & operator=(const cache &) = delete;
};

std::vector<uint8_t> q4_page(int first, int second) {
    assert(first >= -8 && first < 8 && second >= -8 && second < 8);
    std::vector<uint8_t> data(page * pitch);
    for (size_t i = 0; i < data.size(); i += 18) {
        const int nibble = 8 + (i % pitch < pitch / 2 ? first : second);
        data[i] = 0;
        data[i + 1] = 0x3c;
        std::fill_n(data.begin() + i + 2, 16, uint8_t(nibble | (nibble << 4)));
    }
    return data;
}

void write(ggml_tensor * tensor, int row, const std::vector<uint8_t> & data) {
    ggml_backend_tensor_set(tensor, data.data(), size_t(row) * pitch, data.size());
}

std::vector<uint8_t> read(const ggml_tensor * t, int row, int rows) {
    std::vector<uint8_t> bytes(size_t(rows) * pitch);
    ggml_backend_tensor_get(t, bytes.data(), size_t(row) * pitch, bytes.size());
    return bytes;
}

void dirty(const cache & mapped, int first, int rows) {
    const auto invalidate = lookup<dirty_fn>("muse_lc_dirty_v2");
    invalidate(mapped.kv[0]->data, first, rows, mapped.kv[0]->data);
    invalidate(mapped.kv[1]->data, first, rows, nullptr);
}

void attention(ggml_backend_t backend, const cache & mapped, int rows, uint64_t request,
        float group0, float group1) {
    auto * ctx = ggml_init({1u << 20, nullptr, true});
    assert(ctx);
    auto * k = ggml_view_3d(ctx, mapped.kv[0], dim, rows, kv_heads, pitch, pitch / 2, 0);
    auto * v = ggml_view_3d(ctx, mapped.kv[1], dim, rows, kv_heads, pitch, pitch / 2, 0);
    auto * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dim, queries, heads);
    auto * m = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, rows, queries);
    auto * out = ggml_flash_attn_ext(ctx, q, k, v, m, 0.08838835f, 0.f, 0.f);
    ggml_set_output(out);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    assert(ggml_backend_supports_op(backend, out));
    auto * memory = ggml_backend_alloc_ctx_tensors(ctx, backend);
    assert(memory);

    std::vector<uint16_t> mask(size_t(rows) * queries, 0xfc00);
    for (int n = 0; n < queries; ++n) {
        auto * view = mask.data() + size_t(n) * rows;
        std::fill_n(view + signal_row, page, uint16_t{0});
        std::fill_n(view + rows - page, page, uint16_t{0});
    }
    ggml_backend_tensor_memset(q, 0, 0, ggml_nbytes(q));
    ggml_backend_tensor_set(m, mask.data(), 0, ggml_nbytes(m));
    const auto phase = lookup<phase_fn>("dense_attention_phase_v1");
    phase(request, queries, 0, queries);
    assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);
    phase(0, -1, 0, 0);

    std::vector<float> actual(heads * dim * queries);
    ggml_backend_tensor_get(out, actual.data(), 0, ggml_nbytes(out));
    for (int n = 0; n < queries; ++n) {
        for (int h = 0; h < heads; ++h) {
            const float wanted = h < heads / kv_heads ? group0 : group1;
            for (int d = 0; d < dim; ++d) {
                assert(std::abs(actual[(n * heads + h) * dim + d] - wanted) < 1e-4f);
            }
        }
    }
    ggml_backend_buffer_free(memory);
    ggml_free(ctx);
}

void transition(ggml_backend_t backend) {
    auto * device = ggml_backend_cuda_buffer_type(0);
    auto * host = lookup<mapped_fn>("muse_host_kv_type_v1")(device);
    assert(host && host != device);
    cache native(device, native_rows), mapped(host, long_rows);
    assert(std::strcmp(ggml_backend_buffer_name(mapped.buffer), "CUDA0_Mapped_KV") == 0);
    const auto transfer = lookup<transfer_fn>("muse_kv_transfer_v1");
    const auto * stable_native = native.kv[1]->data;
    const auto * stable_mapped = mapped.kv[1]->data;
    const auto head_signal = q4_page(2, 4);
    const auto small_signal = q4_page(6, -2);
    const auto long_signal = q4_page(6, -2);
    for (size_t i = 2; i < native.kv.size(); ++i) {
        write(native.kv[i], int(i) * page, q4_page(int(i % 15) - 7, int(i / 15) + 3));
    }
    write(native.kv[1], signal_row, head_signal);
    write(mapped.kv[1], small_rows - page, small_signal);
    write(mapped.kv[1], long_rows - page, long_signal);
    const auto prefix = read(native.kv[1], 0, native_rows);

    transfer(native.kv.data(), mapped.kv.data(), native.kv.size(), false);
    dirty(mapped, 0, native_rows);
    assert(read(mapped.kv[1], 0, native_rows) == prefix);
    attention(backend, mapped, small_rows, 20, 4.f, 1.f);
    attention(backend, mapped, long_rows, 21, 4.f, 1.f);

    const int logical = long_rows - page;
    const int borrowed_slot = layout.head_rows + logical % layout.recent_rows;
    assert(read(native.kv[1], borrowed_slot, page) == long_signal); // borrowed storage used by attention
    assert(read(mapped.kv[1], 0, native_rows) == prefix);

    const auto revised_head = q4_page(5, -1);
    const auto revised_tail = q4_page(-3, 3);
    write(mapped.kv[1], signal_row, revised_head);
    write(mapped.kv[1], logical, revised_tail);
    dirty(mapped, signal_row, page);
    dirty(mapped, logical, page);
    attention(backend, mapped, long_rows, 22, 1.f, 1.f);
    assert(read(native.kv[1], borrowed_slot, page) == revised_tail);

    const auto updated = read(mapped.kv[1], 0, native_rows);
    transfer(native.kv.data(), mapped.kv.data(), native.kv.size(), true);
    assert(read(native.kv[1], 0, native_rows) == updated);
    assert(native.kv[1]->data == stable_native && mapped.kv[1]->data == stable_mapped);

    // Re-enter the mapped path after the short prefix overwrote the borrowed ring.
    write(native.kv[1], signal_row, q4_page(1, 1));
    transfer(native.kv.data(), mapped.kv.data(), native.kv.size(), false);
    dirty(mapped, 0, native_rows);
    attention(backend, mapped, long_rows, 23, -1.f, 2.f);
    assert(read(native.kv[1], borrowed_slot, page) == revised_tail);
    transfer(native.kv.data(), mapped.kv.data(), native.kv.size(), true);
    assert(read(native.kv[1], 0, native_rows) == read(mapped.kv[1], 0, native_rows));
}
} // namespace

int main() {
    options();
    dispatch checks;
    ggml_log_set(log, &checks);
    auto * device = ggml_backend_cuda_init(0);
    assert(device);
    transition(device);
    ggml_backend_free(device);
    ggml_log_set(nullptr, nullptr);
    assert(checks.head && checks.recent && checks.to_ram == 2 && checks.to_gpu == 2);
    std::puts("38k-next borrowed prefix, recent-ring attention and byte restore passed");
}
