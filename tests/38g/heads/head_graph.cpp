#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static bool head_path = false;
static bool compensated = false;
static bool mixed = false;
static bool cached = false;
static int narrow_groups = 0;

static void log(ggml_log_level, const char * s, void *) {
    if (std::strstr(s, "Muse 38g per-KV-head")) head_path = true;
    if (std::strstr(s, "Muse 38g omitted attention compensation")) compensated = true;
    if (std::strstr(s, "Muse 38g mixed KV attention uses original F16")) mixed = true;
    if (std::strstr(s, "Muse 38g historical GPU page cache active")) cached = true;
    int group, selected, capacity;
    if (std::sscanf(s, "Muse 38g group %d selected %d of %d pages", &group, &selected, &capacity) == 3 &&
            group >= 0 && group < 2 && selected > 0 && selected < capacity) narrow_groups |= 1 << group;
    std::fputs(s, stderr);
}

int main(int argc, char **) {
    const bool require_heads = argc == 1;
    const char * compensate = std::getenv("MUSE_38G_COMPENSATE");
    const bool require_compensation = compensate && std::strcmp(compensate, "1") == 0;
    ggml_log_set(log, nullptr);
    constexpr int width = 128, rows = 65792, head_count = 32;
    const int queries = std::getenv("TEST_QUERIES") ? std::atoi(std::getenv("TEST_QUERIES")) : 2;
    if (queries < 2 || queries > 32) return 12;
    const bool require_mixed = std::getenv("MUSE_38G_MIXED") != nullptr;
    const bool require_cached = std::getenv("MUSE_38G_PAGES") != nullptr;
    constexpr int p0 = 96, p1 = 112, page_rows = 256;
    const ggml_type type = GGML_TYPE_Q4_0;
    const size_t pitch = ggml_row_size(type, width);
    const auto backend = ggml_backend_cuda_init(0);
    if (!backend) return 1;
    const auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    using buft_fn = ggml_backend_buffer_type_t (*)(ggml_backend_buffer_type_t);
    using phase_fn = void (*)(uint64_t, int64_t, int64_t, int32_t);
    using dirty_fn = void (*)(const void *, int, int, const void *);
    const auto mapped = reinterpret_cast<buft_fn>(ggml_backend_reg_get_proc_address(reg, "muse_host_kv_type_v1"));
    const auto phase = reinterpret_cast<phase_fn>(ggml_backend_reg_get_proc_address(reg, "dense_attention_phase_v1"));
    const auto dirty = reinterpret_cast<dirty_fn>(ggml_backend_reg_get_proc_address(reg, "muse_lc_dirty_v2"));
    if (!mapped || !phase || !dirty) return 2;

    const auto host_type = mapped(ggml_backend_get_default_buffer_type(backend));
    auto * host_context = ggml_init({64*1024, nullptr, true});
    auto * context = ggml_init({1024*1024, nullptr, true});
    if (!host_type || !host_context || !context) return 3;
    auto * stored_k = ggml_new_tensor_2d(host_context, type, width*2, rows);
    auto * stored_v = ggml_new_tensor_2d(host_context, type, width*2, rows);
    ggml_set_name(stored_k, "blk.3.attn_k");
    ggml_set_name(stored_v, "blk.3.attn_v");
    const auto host_buffer = ggml_backend_alloc_ctx_tensors_from_buft(host_context, host_type);
    if (!host_buffer) return 4;

    auto * k = ggml_view_3d(context, stored_k, width, rows, 2, pitch*2, pitch, 0);
    auto * v = ggml_view_3d(context, stored_v, width, rows, 2, pitch*2, pitch, 0);
    auto * q = ggml_new_tensor_3d(context, GGML_TYPE_F32, width, queries, head_count);
    auto * mask = ggml_new_tensor_2d(context, GGML_TYPE_F16, rows, queries);
    auto * out = ggml_flash_attn_ext(context, q, k, v, mask, 1.0f/std::sqrt(float(width)), 0.0f, 0.0f);
    // The server observes the final question in tiles of at most eight rows.
    // This is independent of the number of siblings in the next verifier.
    constexpr int question_rows = 2;
    auto * prompt = ggml_new_tensor_3d(context, GGML_TYPE_F32, width, question_rows, head_count);
    auto * prompt_mask = ggml_new_tensor_2d(context, GGML_TYPE_F16, rows, question_rows);
    auto * observed = ggml_flash_attn_ext(context, prompt, k, v, prompt_mask,
            1.0f/std::sqrt(float(width)), 0.0f, 0.0f);
    auto * observe_graph = ggml_new_graph_custom(context, 16, false);
    ggml_build_forward_expand(observe_graph, observed);
    auto * keys_in = ggml_new_tensor_2d(context, GGML_TYPE_F32, width*2, page_rows);
    auto * values_in = ggml_new_tensor_2d(context, GGML_TYPE_F32, width*2, page_rows);
    auto * indices = ggml_new_tensor_1d(context, GGML_TYPE_I64, page_rows);
    auto * writer = ggml_new_graph_custom(context, 16, false);
    ggml_build_forward_expand(writer, ggml_set_rows(context, stored_k, keys_in, indices));
    ggml_build_forward_expand(writer, ggml_set_rows(context, stored_v, values_in, indices));
    const auto buffer = ggml_backend_alloc_ctx_tensors(context, backend);
    if (!buffer || ggml_nbytes(out) != size_t(width*queries*head_count)*sizeof(float)) return 5;
    auto * graph = ggml_new_graph(context);
    ggml_build_forward_expand(graph, out);

    // Separate historical pages dominate for the two GQA groups. The second
    // verifier row cannot see group 0's page, as in an explicit branch mask.
    std::vector<uint8_t> keys(rows*2*pitch, 0), values(rows*2*pitch, 0);
    float packed_input[width]{};
    size_t bytes;
    for (int g = 0; g < 2; ++g) {
        const int page = g == 0 ? p0 : p1;
        packed_input[0] = 8.0f;
        const size_t first = size_t(page*page_rows)*2*pitch + g*pitch;
        bytes = ggml_quantize_chunk(type, packed_input, keys.data() + first, 0, 1, width, nullptr);
        if (bytes != pitch) return 6;
        packed_input[0] = g == 0 ? 1.0f : -2.0f;
        bytes = ggml_quantize_chunk(type, packed_input, values.data() + first, 0, 1, width, nullptr);
        if (bytes != pitch) return 7;
        for (int r = 1; r < page_rows; ++r) {
            std::memcpy(keys.data() + first + r*2*pitch, keys.data() + first, pitch);
            std::memcpy(values.data() + first + r*2*pitch, values.data() + first, pitch);
        }
    }
    // An unused Q4 block has d=0 and therefore dequantizes to zero.
    ggml_backend_tensor_set(stored_k, keys.data(), 0, keys.size());
    ggml_backend_tensor_set(stored_v, values.data(), 0, values.size());
    // A real SET_ROWS graph writes one hot page. Q4 rounds its second value to
    // zero, while the F16 tier retains 0.04. The other head stays in Q4.
    std::vector<int64_t> ids(page_rows);
    std::vector<float> hot_k(width*2*page_rows), hot_v(width*2*page_rows);
    for (int i = 0; i < page_rows; ++i) {
        ids[i] = p0*page_rows + i;
        hot_k[i*width*2] = 8.0f;
        hot_v[i*width*2] = 1.0f;
        hot_v[i*width*2+1] = 0.04f;
    }
    ggml_backend_tensor_set(keys_in, hot_k.data(), 0, ggml_nbytes(keys_in));
    ggml_backend_tensor_set(values_in, hot_v.data(), 0, ggml_nbytes(values_in));
    ggml_backend_tensor_set(indices, ids.data(), 0, ggml_nbytes(indices));
    if (ggml_backend_graph_compute(backend, writer) != GGML_STATUS_SUCCESS) return 13;
    std::vector<uint16_t> masks(rows*queries, 0);
    for (int i = 1; i < queries; ++i) {
        for (int r = p0*page_rows; r < (p0 + 1)*page_rows; ++r) masks[i*rows + r] = 0xfc00;
    }
    ggml_backend_tensor_set(mask, masks.data(), 0, masks.size()*sizeof(uint16_t));
    std::vector<float> query(width*queries*head_count);
    dirty(stored_k->data, rows - queries, queries, stored_k->data);
    phase(21, question_rows, -1, question_rows);
    ggml_backend_tensor_set(prompt, query.data(), 0, ggml_nbytes(prompt));
    ggml_backend_tensor_set(prompt_mask, masks.data(), 0, ggml_nbytes(prompt_mask));
    if (ggml_backend_graph_compute(backend, observe_graph) != GGML_STATUS_SUCCESS) return 8;
    for (size_t i = 0; i < query.size(); i += width) query[i] = 64.0f;
    ggml_backend_tensor_set(q, query.data(), 0, query.size()*sizeof(float));
    phase(21, -1, 9, queries);
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) return 9;
    if (head_path != require_heads || (require_heads && narrow_groups != 3) || compensated != require_compensation ||
            mixed != require_mixed || cached != require_cached) {
        std::fprintf(stderr, "Dispatch heads=%d groups=%d compensation=%d mixed=%d cached=%d\n",
                     head_path, narrow_groups, compensated, mixed, cached);
        return 10;
    }
    std::vector<float> result(query.size());
    ggml_backend_tensor_get(out, result.data(), 0, result.size()*sizeof(float));
    for (int r = 0; r < queries; ++r) {
        for (int h = 0; h < head_count; ++h) {
            const float expected = h >= 16 ? -2.0f : (r == 0 ? 1.0f : 0.0f);
            const float observed = result[(r*head_count + h)*width];
            const float fine = result[(r*head_count + h)*width+1];
            const float want_fine = require_mixed && r == 0 && h < 16 ? 0.04f : 0.0f;
            if (!std::isfinite(fine) || std::abs(fine-want_fine) > 0.001f) {
                std::fprintf(stderr, "F16 detail row=%d head=%d got=%.5f expected=%.5f\n", r, h, fine, want_fine);
                return 14;
            }
            if (!std::isfinite(observed) || std::abs(observed - expected) > 0.01f) {
                std::fprintf(stderr, "row=%d head=%d observed=%.5f expected=%.5f\n", r, h, observed, expected);
                return 11;
            }
        }
    }
    if (require_mixed) {
        // Overwriting only V through the mapped host buffer must also retire
        // the F16 pair on the next sparse pass.
        const size_t first = size_t(p0)*page_rows*2*pitch;
        ggml_backend_tensor_set(stored_v, values.data()+first, first, page_rows*2*pitch);
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) return 15;
        ggml_backend_tensor_get(out, result.data(), 0, ggml_nbytes(out));
        if (!std::isfinite(result[1]) || std::abs(result[1]) > 0.001f) return 16;
        std::printf("SET_ROWS hot precision and external overwrite passed at width %d\n", queries);
    }
    dirty(stored_k->data, 0, -1, stored_k->data);
    ggml_backend_buffer_free(buffer);
    ggml_backend_buffer_free(host_buffer);
    ggml_free(context);
    ggml_free(host_context);
    ggml_backend_free(backend);
    std::puts("Head selection and verifier masks passed");
}
