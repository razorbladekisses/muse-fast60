#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include "muse-38kn-burst.h"
#include "muse-38kn-greedy.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>


namespace {
using namespace muse38kn_burst;
constexpr int dim = 128, heads = 32, kv_heads = 2, history = 256, vocab = 202048, layers = 52;
constexpr int globals = layers / 4;
constexpr int physical_mapped_rows = 4096;
static_assert(2*globals*physical_mapped_rows*144 >= (8u << 20));
constexpr int pitch = 144, bytes_per_head = pitch / kv_heads;
constexpr float scale = 0.08838835f;

using mapped_type = ggml_backend_buffer_type_t (*)(ggml_backend_buffer_type_t);
using transfer = void (*)(ggml_tensor * const *, ggml_tensor * const *, size_t, bool);
using phase = void (*)(uint64_t, int64_t, int64_t, int32_t);

template<class Fn>
Fn proc(const char * name) {
    const auto result = reinterpret_cast<Fn>(ggml_backend_reg_get_proc_address(ggml_backend_cuda_reg(), name));
    assert(result);
    return result;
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
    set("MUSE_38KN_MASK", "800000030"); // 5, 6 and 36
    set("MUSE_38KN_VALIDATE", "1");
    set("MUSE_IQ2_1M", "1");
    set("MUSE_HOST_KV", "1");
    set("MUSE_KV_DIRECT", "10");
    set("MUSE_GPU_PREFIX", "65536");
    set("MUSE_LC_38C", "1");
    set("MUSE_LC_ASYNC", "1");
    set("MUSE_LC_RECENT", "8192");
    set("MUSE_LC_SPARSE", "1048576");
    set("MUSE_38G", "1");
    set("MUSE_38G_GRAPH", "1");
    set("MUSE_38I", "1");
    set("MUSE_38I_REUSE", "1");
    set("MUSE_38I_TRANSFER", "1");
    set("MUSE_38I_DRAFT", "1");
    set("MUSE_38J", "1");
    set("MUSE_38J_MASK", "1");
    set("MUSE_VERIFY_CAPTURE", "1");
    set("GGML_CUDA_GRAPH_CHUNK_SIZE", "17");
}

ggml_tensor * cache_tensor(ggml_context * ctx, int layer, bool value, int capacity = history) {
    auto * tensor = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, dim*kv_heads, capacity);
    ggml_format_name(tensor, value ? "cache_v_l%d" : "cache_k_l%d", layer);
    return tensor;
}

void fill_cache(ggml_tensor * tensor, float fill) {
    std::vector<float> source(size_t(dim)*kv_heads*tensor->ne[1], fill);
    std::vector<uint8_t> packed(ggml_nbytes(tensor));
    assert(ggml_quantize_chunk(tensor->type, source.data(), packed.data(), 0, tensor->ne[1], dim*kv_heads, nullptr) == packed.size());
    ggml_backend_tensor_set(tensor, packed.data(), 0, packed.size());
}

ggml_tensor * view(ggml_context * ctx, ggml_tensor * tensor) {
    return ggml_view_3d(ctx, tensor, dim, history, kv_heads, pitch, bytes_per_head, 0);
}

float first(const ggml_tensor * t) {
    float out = 0.f;
    ggml_backend_tensor_get(t, &out, 0, sizeof(out));
    return out;
}
// A split CPU embedding lookup feeds a real CUDA normalization and the same
// resident or mapped attention layout as the prebuilt-input checks.
class fresh_split {
public:
    ggml_context * ctx = nullptr;
    ggml_backend_sched_t sched = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_tensor * ingress = nullptr;
    ggml_tensor * table = nullptr;
    ggml_tensor * normalized = nullptr;
    ggml_tensor * last_attention = nullptr;
    ggml_tensor * logits = nullptr;
    static constexpr float eps = 1e-6f;
    static constexpr float sentinel = -40.f;

    fresh_split(ggml_backend_t gpu, ggml_backend_t cpu, const std::array<ggml_tensor *, 2*globals> & kv,
                ggml_tensor * swa_k, ggml_tensor * swa_v, bool use_ids) {
        constexpr int width = muse38kn_rounds::width;
        ctx = ggml_init({2u << 20, nullptr, true});
        assert(ctx);
        graph = ggml_new_graph(ctx);
        ggml_tensor * embd = nullptr;
        if (use_ids) {
            // Match the model's CPU GET_ROWS and selection before embd_norm.
            table = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, width, 1024);
            ggml_set_name(table, "token_embd.weight");
            ggml_set_input(table);
            ingress = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, rows);
            ggml_set_name(ingress, "inp_tokens");
            ggml_set_input(ingress);
            auto * raw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, rows);
            ggml_set_name(raw, "inp_embd");
            ggml_set_input(raw);
            ggml_tensor * paths[] = {ggml_get_rows(ctx, table, ingress), raw};
            ggml_build_forward_order(graph, paths[0]);
            embd = ggml_build_forward_select(graph, paths, 2, 0);
        } else {
            ingress = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, rows);
            embd = ggml_dup(ctx, ingress);
        }
        ggml_set_name(embd, "embd");
        normalized = ggml_rms_norm(ctx, embd, eps);
        ggml_set_name(normalized, "embd_norm");
        // Expose exactly the output computed from the staged input.
        ggml_set_output(normalized);
        auto * q = ggml_view_3d(ctx, normalized, dim, rows, heads, width*sizeof(float), dim*sizeof(float), 0);
        auto * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, history, rows);
        auto * logits_input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, vocab, rows);
        logits = ggml_dup(ctx, logits_input);
        ggml_set_name(logits, "result_output");
        ggml_set_output(logits);
        for (auto * tensor : {ingress, mask, logits_input}) ggml_set_input(tensor);

        std::array<ggml_tensor *, layers> attention{};
        for (int i = 0; i < layers; ++i) {
            const bool global = i % 4 == 3;
            const int idx = 2*(i/4);
            auto * k = view(ctx, global ? kv[idx] : swa_k);
            auto * v = view(ctx, global ? kv[idx+1] : swa_v);
            attention[i] = ggml_flash_attn_ext(ctx, q, k, v, mask, scale, 0.f, 0.f);
            ggml_format_name(attention[i], "fresh-attention-%d", i);
            ggml_build_forward_expand(graph, attention[i]);
            assert(ggml_backend_supports_op(gpu, attention[i]));
        }
        last_attention = attention.back();
        ggml_set_output(last_attention);
        ggml_build_forward_expand(graph, logits);

        std::array<ggml_backend_t, 2> backends{gpu, cpu};
        sched = ggml_backend_sched_new(backends.data(), nullptr, 2, ggml_graph_size(graph), false, true);
        assert(sched);
        if (table) ggml_backend_sched_set_tensor_backend(sched, table, cpu);
        ggml_backend_sched_set_tensor_backend(sched, ingress, cpu);
        ggml_backend_sched_set_tensor_backend(sched, embd, cpu);
        ggml_backend_sched_set_tensor_backend(sched, normalized, gpu);
        ggml_backend_sched_set_tensor_backend(sched, mask, gpu);
        ggml_backend_sched_set_tensor_backend(sched, logits_input, gpu);
        ggml_backend_sched_set_tensor_backend(sched, logits, gpu);
        for (auto * node : attention) ggml_backend_sched_set_tensor_backend(sched, node, gpu);
        assert(ggml_backend_sched_alloc_graph(sched, graph));
        assert(ggml_backend_sched_get_n_splits(sched) >= 2);
        assert(ggml_backend_sched_get_tensor_backend(sched, embd) == cpu);
        assert(ggml_backend_sched_get_tensor_backend(sched, normalized) == gpu);

        const std::vector<uint16_t> mask_data(history*rows, 0);
        const std::vector<float> second_source(size_t(vocab)*rows, 2.5f);
        ggml_backend_tensor_set(mask, mask_data.data(), 0, ggml_nbytes(mask));
        ggml_backend_tensor_set(logits_input, second_source.data(), 0, ggml_nbytes(logits_input));
    }

    ~fresh_split() {
        ggml_backend_sched_free(sched);
        ggml_free(ctx);
    }

    fresh_split(const fresh_split &) = delete;
    fresh_split & operator=(const fresh_split &) = delete;

    static std::vector<float> embeddings(const int32_t * tokens, bool normalize) {
        constexpr int width = muse38kn_rounds::width;
        std::vector<float> out(size_t(width)*rows);
        for (int row = 0; row < rows; ++row) {
            const int token = tokens[row];
            assert(token >= 0 && token < vocab);
            const int column = token % width;
            const float a = (2 + token % 19)*0.03125f;
            const float b = -a*0.25f;
            const float factor = normalize ? 1.f / std::sqrt(eps + (a*a + b*b)/width) : 1.f;
            out[size_t(row)*width + column] = a*factor;
            out[size_t(row)*width + (column + width/2) % width] = b*factor;
        }
        return out;
    }

    void set_inputs(const int32_t * tokens) const {
        const auto input = embeddings(tokens, false);
        const std::vector<float> untouched(size_t(muse38kn_rounds::width)*rows, sentinel);
        if (table) {
            constexpr int width = muse38kn_rounds::width;
            std::array<ggml_fp16_t, width> row{};
            for (int i = 0; i < rows; ++i) {
                assert(tokens[i] >= 0 && tokens[i] < table->ne[1]);
                ggml_fp32_to_fp16_row(input.data() + size_t(i)*width, row.data(), width);
                ggml_backend_tensor_set(table, row.data(), size_t(tokens[i])*sizeof(row), sizeof(row));
            }
            ggml_backend_tensor_set(ingress, tokens, 0, ggml_nbytes(ingress));
        } else {
            ggml_backend_tensor_set(ingress, input.data(), 0, ggml_nbytes(ingress));
        }
        ggml_backend_tensor_set(normalized, untouched.data(), 0, ggml_nbytes(normalized));
        ggml_backend_tensor_set(last_attention, &sentinel, 0, sizeof(sentinel));
        ggml_backend_tensor_set(logits, &sentinel, 0, sizeof(sentinel));
    }

    void verify(const int32_t * actual_tokens, const int32_t * planned) const {
        std::vector<float> got(ggml_nelements(normalized));
        ggml_backend_tensor_get(normalized, got.data(), 0, ggml_nbytes(normalized));
        if (!actual_tokens) {
            // GGML may reuse the CPU->CUDA input copy as in-place RMS storage.
            // In that case a skipped stage must still contain the exact raw input.
            const bool aliases_ingress = normalized->src[0]->data == normalized->data;
            const auto expected = aliases_ingress ? embeddings(planned, false) : std::vector<float>(got.size(), sentinel);
            if (got != expected) {
                const auto index = std::mismatch(got.begin(), got.end(), expected.begin()).first - got.begin();
                std::fprintf(stderr, "Skipped RMS storage alias=%d src=%s row element %lld actual=%g expected=%g\n",
                        int(aliases_ingress), normalized->src[0]->name, static_cast<long long>(index),
                        got[index], expected[index]);
            }
            assert(got == expected);
            assert(first(last_attention) == sentinel && first(logits) == sentinel);
            return;
        }
        const auto expected = embeddings(actual_tokens, true);
        for (size_t i = 0; i < expected.size(); ++i) {
            assert(std::abs(got[i] - expected[i]) < 0.002f);
        }
        assert(std::abs(first(last_attention) - 1.f) < 0.025f);
        assert(first(logits) == 2.5f);
    }
};

void check_fresh(ggml_backend_t gpu, ggml_backend_t cpu, ggml_cgraph * first_graph,
                 ggml_tensor * first_input, ggml_tensor * first_output,
                 const std::array<ggml_tensor *, 2*globals> & resident_kv,
                 const std::array<ggml_tensor *, 2*globals> & mapped_kv,
                 ggml_tensor * swa_k, ggml_tensor * swa_v, bool use_ids) {
    namespace rounds_api = muse38kn_rounds;
    auto reset_backend = proc<reset>("muse_38kn_burst_reset_v1");
    auto arm_backend = proc<arm>("muse_38kn_burst_arm_v1");
    auto read_backend = proc<read>("muse_38kn_burst_rows_v1");
    auto read_receipt = proc<rounds_api::read>(rounds_api::symbol);
    auto set_phase = proc<phase>("dense_attention_phase_v1");
    fresh_split resident(gpu, cpu, resident_kv, swa_k, swa_v, use_ids);
    fresh_split mapped(gpu, cpu, mapped_kv, swa_k, swa_v, use_ids);

    constexpr std::array<int32_t, rows> alternative{999, 300, 301, 302, 303, 304, 305, 306};
    constexpr std::array<int32_t, rows> original{107, 108, 109, 110, 111, 112, 113, 114};
    constexpr int history_prefix = 40;
    constexpr int bonus_source = history_prefix + 3;
    enum class trial { warm, change, tied, early_reject, no_change, fallback };
    const auto run = [&](fresh_split & target, uint64_t request, const std::array<int32_t, rows> & planned, trial mode) {
        reset_backend();
        rounds_api::session plan{};
        plan.request = request;
        plan.total = total_rows;
        plan.size = rounds_api::history_size;
        for (int i = 0; i < plan.size; ++i) plan.history[i] = 12000 + i;
        for (int row = 0; row < rows; ++row) plan.inputs[row] = 99 + row;
        std::copy(planned.begin(), planned.end(), plan.inputs + rows);
        std::copy_n(plan.inputs + rows - 3, 3, plan.history + history_prefix);
        std::copy(alternative.begin(), alternative.end(), plan.history + bonus_source);

        choices choice{};
        choice.history = &plan;
        std::vector<float> scores(size_t(vocab)*rows, 0.f);
        for (int row = 0; row < rows; ++row) {
            choice.next[row] = plan.inputs[row + 1];
            scores[size_t(row)*vocab + choice.next[row]] = 10.f;
        }
        if (mode != trial::warm) {
            assert(planned[0] != alternative[0]);
            scores[size_t(rows - 1)*vocab + alternative[0]] = mode == trial::tied ? 10.f : 11.f;
        }
        if (mode == trial::early_reject) scores[size_t(2)*vocab + 345] = 11.f;
        ggml_backend_tensor_set(first_input, scores.data(), 0, ggml_nbytes(first_input));
        assert(ggml_backend_graph_compute(gpu, first_graph) == GGML_STATUS_SUCCESS);

        assert(arm_backend(gpu, first_output, &choice));
        target.set_inputs(planned.data());
        set_phase(request, -1, 1, rows);
        assert(ggml_backend_sched_graph_compute(target.sched, target.graph) == GGML_STATUS_SUCCESS);
        set_phase(0, -1, 0, 0);
        const int cutoff = read_backend();
        rounds_api::receipt receipt{};
        const bool has_receipt = read_receipt(&receipt);
        assert(!has_receipt || receipt.request == plan.request);
        const bool skipped = mode == trial::no_change || mode == trial::early_reject;
        assert(cutoff == (skipped ? rows : total_rows));
        if (mode == trial::change) {
            assert(has_receipt && receipt.changed == (1u << 1));
            assert(receipt.source[1] == bonus_source);
            assert(std::equal(plan.inputs, plan.inputs + rows, receipt.inputs));
            assert(std::equal(alternative.begin(), alternative.end(), receipt.inputs + rows));
            target.verify(alternative.data(), planned.data());
        } else {
            assert(!has_receipt || receipt.changed == 0);
            target.verify(skipped ? nullptr : planned.data(), planned.data());
        }
    };

    constexpr uint64_t seeded = 110, unrelated = 220, incomplete = 330, fallback = 440;
    for (int pass = 0; pass < 3; ++pass) run(resident, seeded, alternative, trial::warm);
    run(resident, seeded, original, trial::change);
    run(resident, seeded, original, trial::tied);
    run(resident, seeded, original, trial::early_reject);
    if (use_ids) {
        // Consecutive replacements must compare against the new token IDs.
        // Disagreement in a later stage irrevocably stops all subsequent work.
        const auto chain = [&](int total, int reject_at) {
            reset_backend();
            rounds_api::session plan{};
            plan.request = seeded;
            plan.total = total;
            plan.size = 19;
            for (int i = 0; i < rows; ++i) plan.inputs[i] = 99 + i;
            for (int i = rows; i < total; i += rows) std::copy_n(original.data(), rows, plan.inputs + i);
            std::copy_n(plan.inputs + rows - 3, 3, plan.history);
            std::copy_n(alternative.data(), rows, plan.history + 3);
            std::copy_n(alternative.data(), rows, plan.history + 11);
            std::vector<float> scores(size_t(vocab)*rows, 0.f);
            uint32_t changed = 0;
            const auto save = proc<save_greedy>(save_symbol);
            greedy_rows compact{};
            std::vector<int> winners(total, -1);
            // Queue every stage before reading any device decision.
            for (int offset = rows; offset < total; offset += rows) {
                choices choice{};
                choice.offset = offset - rows;
                choice.total = total;
                if (choice.offset == 0) choice.history = &plan;
                std::fill(scores.begin(), scores.end(), 0.f);
                for (int i = 0; i < rows; ++i) {
                    choice.next[i] = plan.inputs[choice.offset + i + 1];
                    const int winner = i == rows - 1 ? alternative[0] :
                        choice.offset ? alternative[i + 1] : choice.next[i];
                    scores[size_t(i)*vocab + winner] = 10.f;
                    if (!reject_at || offset <= reject_at) winners[choice.offset+i] = winner;
                }
                if (offset == reject_at) {
                    scores[size_t(3)*vocab + 77] = 11.f;
                    winners[choice.offset+3] = 77;
                }
                ggml_backend_tensor_set(first_output, scores.data(), 0, ggml_nbytes(first_output));
                assert(arm_backend(gpu, first_output, &choice));
                assert(save(gpu, first_output, &choice, compact));
                resident.set_inputs(original.data());
                set_phase(plan.request, -1, 1, rows);
                assert(ggml_backend_sched_graph_compute(resident.sched, resident.graph) == GGML_STATUS_SUCCESS);
                set_phase(0, -1, 0, 0);
                const bool run_stage = reject_at == 0 || offset < reject_at;
                if (run_stage) changed |= (1u << (offset / rows));
                resident.verify(run_stage ? alternative.data() : nullptr, original.data());
            }
            choices last{};
            last.total = total;
            last.offset = total - rows;
            std::fill(scores.begin(), scores.end(), 0.f);
            for (int i = 0; i < rows; ++i) {
                scores[size_t(i)*vocab + 2048+i] = 10.f;
                if (!reject_at) winners[last.offset+i] = 2048+i;
            }
            ggml_backend_tensor_set(first_output, scores.data(), 0, ggml_nbytes(first_output));
            assert(save(gpu, first_output, &last, compact));
            ggml_backend_synchronize(gpu);
            assert(read_backend() == (reject_at ? reject_at : total));
            for (int i = 0; i < total; ++i) assert(compact.winner(i) == winners[i]);
            compact.release(compact);
            rounds_api::receipt actual{};
            assert(read_receipt(&actual) && actual.request == plan.request && actual.changed == changed);
            for (int offset = 0; offset < total; offset += rows) {
                const bool replaced = (changed & (1u << (offset / rows))) != 0;
                const auto * expected = replaced ? alternative.data() : plan.inputs + offset;
                assert(std::equal(expected, expected + rows, actual.inputs + offset));
                if (replaced) assert(actual.source[offset / rows] == (offset == rows ? 3 : 11));
            }
        };
        chain(32, 0);
        chain(64, 0);
        chain(64, 24);
        chain(64, 48);
        std::puts("Token lookup, successive device proposals and later rejection passed");
    }
    run(resident, unrelated, original, trial::no_change);
    auto absent = alternative;
    absent.back() = 411;
    run(resident, incomplete, absent, trial::warm);
    run(resident, incomplete, original, trial::no_change);
    run(resident, fallback, alternative, trial::warm);
    run(mapped, fallback, original, trial::fallback);
    reset_backend();
    std::puts("Fresh CUDA n-gram proposal changed normalized embeddings and passed fallback checks");
}

} // namespace

int main(int argc, char ** argv) {
    const bool mapped_run = argc == 2 && std::strcmp(argv[1], "--mapped") == 0;
    const bool fresh_run = argc == 2 && std::strcmp(argv[1], "--fresh") == 0;
    const bool token_run = argc == 2 && std::strcmp(argv[1], "--tokens") == 0;
    assert(argc == 1 || mapped_run || fresh_run || token_run);
    options();
    auto * gpu = ggml_backend_cuda_init(0);
    auto * cpu = ggml_backend_cpu_init();
    assert(gpu && cpu);
    auto * native = ggml_backend_cuda_buffer_type(0);
    auto * mapped = proc<mapped_type>("muse_host_kv_type_v1")(native);
    assert(native && mapped && native != mapped);
    auto * resident_ctx = ggml_init({1u << 20, nullptr, true});
    auto * mapped_ctx = ggml_init({1u << 20, nullptr, true});
    auto * first_ctx = ggml_init({1u << 20, nullptr, true});
    auto * second_ctx = ggml_init({2u << 20, nullptr, true});
    assert(resident_ctx && mapped_ctx && first_ctx && second_ctx);

    // The same 13 global K/V pairs first live in mapped RAM and then use
    // the production prefix transfer into the short-context CUDA cache.
    std::array<ggml_tensor *, 2*globals> native_kv{}, mapped_kv{};
    for (int i = 0; i < 2*globals; ++i) {
        native_kv[i] = cache_tensor(resident_ctx, 4*(i/2) + 3, i % 2);
        mapped_kv[i] = cache_tensor(mapped_ctx, 4*(i/2) + 3, i % 2, physical_mapped_rows);
    }
    auto * swa_k = cache_tensor(resident_ctx, 0, false);
    auto * swa_v = cache_tensor(resident_ctx, 0, true);
    auto * resident_buf = ggml_backend_alloc_ctx_tensors_from_buft(resident_ctx, native);
    auto * mapped_buf = ggml_backend_alloc_ctx_tensors_from_buft(mapped_ctx, mapped);
    assert(resident_buf && mapped_buf);
    fill_cache(swa_k, 0.f);
    fill_cache(swa_v, 1.f);
    for (int i = 0; i < 2*globals; ++i) fill_cache(mapped_kv[i], float(i % 2));
    proc<transfer>("muse_kv_transfer_v1")(native_kv.data(), mapped_kv.data(), native_kv.size(), true);

    auto * first_input = ggml_new_tensor_2d(first_ctx, GGML_TYPE_F32, vocab, rows);
    auto * first_output = ggml_dup(first_ctx, first_input);
    auto * first_graph = ggml_new_graph(first_ctx);
    ggml_set_output(first_output);
    ggml_build_forward_expand(first_graph, first_output);
    auto * first_buf = ggml_backend_alloc_ctx_tensors(first_ctx, gpu);
    assert(first_buf);

    if (fresh_run || token_run) {
        check_fresh(gpu, cpu, first_graph, first_input, first_output, native_kv, mapped_kv, swa_k, swa_v, token_run);
        ggml_backend_buffer_free(first_buf);
        ggml_backend_buffer_free(mapped_buf);
        ggml_backend_buffer_free(resident_buf);
        ggml_free(second_ctx);
        ggml_free(first_ctx);
        ggml_free(mapped_ctx);
        ggml_free(resident_ctx);
        ggml_backend_free(cpu);
        ggml_backend_free(gpu);
        return 0;
    }

    auto * in = ggml_new_tensor_3d(second_ctx, GGML_TYPE_F32, dim, rows, heads);
    auto * cpu_embd = ggml_dup(second_ctx, in);
    auto * mask = ggml_new_tensor_2d(second_ctx, GGML_TYPE_F16, history, rows);
    auto * second_input = ggml_new_tensor_2d(second_ctx, GGML_TYPE_F32, vocab, rows);
    auto * second_output = ggml_dup(second_ctx, second_input);
    ggml_set_name(second_output, "result_output");
    ggml_set_output(second_output);
    ggml_set_input(in);
    ggml_set_input(mask);
    ggml_set_input(second_input);

    auto * second_graph = ggml_new_graph(second_ctx);
    std::array<ggml_tensor *, layers> attention{};
    for (int i = 0; i < layers; ++i) {
        const bool global = i % 4 == 3;
        const int kvid = 2*(i/4);
        const auto & buf = mapped_run ? mapped_kv : native_kv;
        auto * k = view(second_ctx, global ? buf[kvid] : swa_k);
        auto * v = view(second_ctx, global ? buf[kvid+1] : swa_v);
        attention[i] = ggml_flash_attn_ext(second_ctx, cpu_embd, k, v, mask, scale, 0.f, 0.f);
        ggml_format_name(attention[i], "copy-attention-%d", i);
        ggml_build_forward_expand(second_graph, attention[i]);
        assert(ggml_backend_supports_op(gpu, attention[i]));
    }
    ggml_set_output(attention.back());
    ggml_build_forward_expand(second_graph, second_output);

    std::array<ggml_backend_t, 2> backends{gpu, cpu};
    auto * sched = ggml_backend_sched_new(backends.data(), nullptr, 2, ggml_graph_size(second_graph), false, true);
    assert(sched);
    ggml_backend_sched_set_tensor_backend(sched, in, cpu);
    ggml_backend_sched_set_tensor_backend(sched, cpu_embd, cpu);
    ggml_backend_sched_set_tensor_backend(sched, mask, gpu);
    ggml_backend_sched_set_tensor_backend(sched, second_input, gpu);
    ggml_backend_sched_set_tensor_backend(sched, second_output, gpu);
    for (auto * node : attention) ggml_backend_sched_set_tensor_backend(sched, node, gpu);
    assert(ggml_backend_sched_alloc_graph(sched, second_graph));
    assert(ggml_backend_sched_get_n_splits(sched) >= 2);
    assert(ggml_backend_sched_get_tensor_backend(sched, cpu_embd) == cpu);
    assert(ggml_backend_sched_get_tensor_backend(sched, second_output) == gpu);

    const std::vector<float> query(dim*rows*heads, 0.15f);
    const std::vector<uint16_t> visible(history*rows, 0);
    const std::vector<float> output_value(size_t(vocab)*rows, 2.5f);
    ggml_backend_tensor_set(in, query.data(), 0, ggml_nbytes(in));
    ggml_backend_tensor_set(mask, visible.data(), 0, ggml_nbytes(mask));
    ggml_backend_tensor_set(second_input, output_value.data(), 0, ggml_nbytes(second_input));

    auto reset_backend = proc<reset>("muse_38kn_burst_reset_v1");
    auto arm_backend = proc<arm>("muse_38kn_burst_arm_v1");
    auto read_backend = proc<read>("muse_38kn_burst_rows_v1");
    auto set_phase = proc<phase>("dense_attention_phase_v1");
    std::vector<float> source(output_value.size(), 0.f);
    choices expected{};
    for (int row = 0; row < rows; ++row) {
        expected.next[row] = 100 + row;
        source[size_t(row)*vocab + expected.next[row]] = 10.f;
    }
    const float sentinel = -40.f;
    const auto run = [&](int width, int rejected_offset, int invalid_offset = -1) {
        assert(width_ok(width));
        reset_backend();
        assert(read_backend() == 0);
        expected.total = width;
        std::array<float, max_rows / rows> actual_outputs{}, actual_attention{};
        int stage = 0;
        for (int offset = 0; offset < width - rows; offset += rows, ++stage) {
            const bool reject = offset == rejected_offset;
            source[size_t(rows - 1)*vocab + 999] = reject ? 11.f : 0.f;
            ggml_backend_tensor_set(first_input, source.data(), 0, ggml_nbytes(first_input));
            assert(ggml_backend_graph_compute(gpu, first_graph) == GGML_STATUS_SUCCESS);
            expected.offset = offset == invalid_offset ? offset + 1 : offset;
            assert(arm_backend(gpu, first_output, &expected) == (invalid_offset < 0 || offset < invalid_offset));
            ggml_backend_tensor_set(second_output, &sentinel, 0, sizeof(sentinel));
            ggml_backend_tensor_set(attention.back(), &sentinel, 0, sizeof(sentinel));
            set_phase(1, -1, 1 + offset, rows);
            assert(ggml_backend_sched_graph_compute(sched, second_graph) == GGML_STATUS_SUCCESS);
            set_phase(0, -1, 0, 0);
            actual_outputs[stage] = first(second_output);
            actual_attention[stage] = first(attention.back());
        }
        const int cutoff = read_backend();
        int first_omission = width;
        for (int i = 0; i < stage; ++i) {
            if (actual_outputs[i] == sentinel) {
                assert(!mapped_run && rejected_offset >= 0 && rows*i >= rejected_offset);
                assert(actual_attention[i] == sentinel);
                if (first_omission == width) first_omission = rows*(i + 1);
            } else {
                assert(actual_outputs[i] == output_value[0]);
                assert(std::abs(actual_attention[i] - 1.f) < 0.025f);
                // An explicit arming failure is allowed to run later stages eagerly.
                assert(first_omission == width || invalid_offset >= 0);
            }
        }
        assert(cutoff == first_omission);
        reset_backend();
        return cutoff;
    };

    for (int i = 0; i < 3; ++i) assert(run(total_rows, -1) == total_rows);
    bool skipped = false;
    for (int i = 0; i < 3; ++i) {
        if (run(total_rows, 0) == rows) skipped = true;
    }
    assert(skipped != mapped_run);
    assert(run(total_rows, -1) == total_rows);
    assert(run(32, 8) == (mapped_run ? 32 : 16));
    assert(run(64, 40) == (mapped_run ? 64 : 48));
    assert(run(32, 0, 8) == (mapped_run ? 32 : 8));
    assert(run(64, -1) == 64);

    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(first_buf);
    ggml_backend_buffer_free(mapped_buf);
    ggml_backend_buffer_free(resident_buf);
    ggml_free(second_ctx);
    ggml_free(first_ctx);
    ggml_free(mapped_ctx);
    ggml_free(resident_ctx);
    ggml_backend_free(cpu);
    ggml_backend_free(gpu);
    std::puts(mapped_run ?
            "Mapped target graph declined conditional capture and completed both stages" :
            "CUDA target graph with CPU input split skipped and executed the second 52-layer stage as expected");
}
