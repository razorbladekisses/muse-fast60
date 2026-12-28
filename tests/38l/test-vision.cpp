#include "muse-38l-vision.h"

#include "ggml-cpp.h"

#include <cstdio>
#include <stdexcept>
#include <string>

static void check(bool ok, const char * reason) {
    if (!ok) {
        throw std::runtime_error(reason);
    }
}

static void check_graph(ggml_backend_t device, ggml_backend_t cpu) {
    ggml_backend_t backends[] = { device, cpu };
    const int n_backends = device == cpu ? 1 : 2;
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, nullptr, n_backends, 128, false, true));
    ggml_context_ptr ctx(ggml_init({
        ggml_tensor_overhead() * 16 + ggml_graph_overhead_custom(16, false),
        nullptr,
        true,
    }));
    check(ctx != nullptr && sched != nullptr, "graph context allocation failed");

    auto * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 1);
    auto * w = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 4);
    ggml_set_input(x);
    ggml_set_input(w);
    auto * projection = ggml_mul_mat(ctx.get(), w, x);
    auto * v = ggml_reshape_1d(ctx.get(), projection, 4);
    auto * z = ggml_add(ctx.get(), v, v);
    auto * graph = ggml_new_graph_custom(ctx.get(), 16, false);
    ggml_build_forward_expand(graph, z);

    if (device != cpu) {
        const ggml_op op = z->op;
        z->op = GGML_OP_MAP_CUSTOM1;
        check(muse38l_vision::prepare_graph(sched.get(), graph, device) == z, "CPU-only op accepted");
        z->op = op;
    }

    check(!muse38l_vision::prepare_graph(sched.get(), graph, device), "projection graph is unsupported");
    check(ggml_backend_sched_reserve(sched.get(), graph), "reserve failed");
    // Allocation rebuilds the graph after reservation because the scheduler may rewrite input edges.
    x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 1);
    w = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 4);
    ggml_set_input(x);
    ggml_set_input(w);
    projection = ggml_mul_mat(ctx.get(), w, x);
    v = ggml_reshape_1d(ctx.get(), projection, 4);
    z = ggml_add(ctx.get(), v, v);
    ggml_graph_clear(graph);
    ggml_build_forward_expand(graph, z);
    check(!muse38l_vision::prepare_graph(sched.get(), graph, device), "rebuilt graph is unsupported");
    check(ggml_backend_sched_alloc_graph(sched.get(), graph), "projection graph allocation failed");
    if (const auto * misplaced = muse38l_vision::misplaced_node(sched.get(), graph, device)) {
        std::string reason = std::string("graph left selected device ") + ggml_backend_name(device);
        auto * assigned = ggml_backend_sched_get_tensor_backend(sched.get(), const_cast<ggml_tensor *>(misplaced));
        auto * buft = ggml_backend_buffer_get_type(misplaced->buffer);
        reason += std::string(" (assigned ") + (assigned ? ggml_backend_name(assigned) : "none") +
            ", buffer " + ggml_backend_buft_name(buft) + ")";
        throw std::runtime_error(reason);
    }
    if (device != cpu) {
        check(muse38l_vision::misplaced_node(sched.get(), graph, cpu) != nullptr, "wrong device accepted");
    }
    const float input[] = { -3.0f, 0.0f, 1.0f, 4.5f };
    float output[4] {};
    const float identity[] = {
         1, 0, 0, 0,
         0, 1, 0, 0,
         0, 0, 1, 0,
         0, 0, 0, 1,
    };
    ggml_backend_tensor_set(x, input, 0, sizeof(input));
    ggml_backend_tensor_set(w, identity, 0, sizeof(identity));
    check(ggml_backend_sched_graph_compute(sched.get(), graph) == GGML_STATUS_SUCCESS, "add failed");
    ggml_backend_tensor_get(z, output, 0, sizeof(output));
    for (int i = 0; i < 4; ++i) {
        check(output[i] == 2 * input[i], "wrong add result");
    }
}

int main(int argc, char ** argv) {
    try {
        ggml_backend_load_all();
        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        ggml_backend_ptr cpu(ggml_backend_dev_init(cpu_dev, nullptr));
        check(cpu != nullptr, "missing CPU backend");
        check(!muse38l_vision::is_secondary_gpu(true, nullptr), "accepted missing accelerator");
        check(!muse38l_vision::is_secondary_gpu(true, cpu_dev), "accepted CPU");
        auto * primary = ggml_backend_dev_by_name("CUDA0");
        auto * secondary = ggml_backend_dev_by_name("CUDA1");
        check(!muse38l_vision::is_secondary_gpu(true, primary), "accepted the primary GPU");
        check(!muse38l_vision::is_secondary_gpu(false, secondary), "accepted disabled GPU offload");
        if (secondary != nullptr) {
            check(muse38l_vision::is_secondary_gpu(true, secondary), "did not select CUDA1");
        }
        check_graph(cpu.get(), cpu.get());
        if (argc == 2) {
            auto * check_dev = ggml_backend_dev_by_name(argv[1]);
            check(check_dev != nullptr, "requested test device is unavailable");
            ggml_backend_ptr accelerator(ggml_backend_dev_init(check_dev, nullptr));
            check(accelerator != nullptr, "accelerator initialization failed");
            check_graph(accelerator.get(), cpu.get());
        }
        std::puts("Muse 38l vision device and graph checks passed");
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
