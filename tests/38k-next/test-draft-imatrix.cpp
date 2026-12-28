#include "muse-38kn-draft-imatrix.h"

#include "ggml-alloc.h"
#include "ggml-cpu.h"

#include <cassert>
#include <iostream>

using namespace muse38kn::draft_imatrix;
namespace fs = std::filesystem;

static void cpu_graph_fixture(const fs::path & output) {
    auto * ctx = ggml_init({ggml_tensor_overhead() * 12, nullptr, true});
    auto * cpu = ggml_backend_cpu_init();
    assert(ctx && cpu);
    std::array<ggml_tensor *, 2> graphs{};
    for (int i = 0; i < 2; ++i) {
        const int ncols = i == 0 ? width : ffn_width;
        auto * weight = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ncols, 1);
        auto * activation = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ncols, minimum_rows);
        graphs[i] = ggml_mul_mat(ctx, weight, activation);
    }
    auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    assert(buffer);

    for (auto * graph : graphs) {
        auto * activation = graph->src[1];
        const size_t ncols = size_t(activation->ne[0]);
        std::vector<float> values(ncols * minimum_rows, 0.5f);
        for (int row = 0; row < minimum_rows; ++row) {
            values[size_t(row) * ncols] = 1.0f;
        }
        ggml_backend_tensor_set(activation, values.data(), 0, values.size() * sizeof(float));
    }

    {
        collector data(output);
        auto * graph = graphs[0];
        ggml_set_name(graph->src[0], "blk.0.ffn_gate.weight");
        assert(!collector::callback(graph, true, &data));
        data.activate();
        ggml_set_name(graph->src[0], "blk.5.ffn_gate.weight");
        assert(!collector::callback(graph, true, &data));

        for (int layer = 0; layer < layers; ++layer) {
            for (size_t i = 0; i < projections.size(); ++i) {
                graph = graphs[i == 2];
                const std::string name = "blk." + std::to_string(layer) + "." + std::string(projections[i]);
                ggml_set_name(graph->src[0], name.c_str());
                assert(projection_index(name) == 3 * layer + int(i));
                assert(collector::callback(graph, true, &data));
                assert(collector::callback(graph, false, &data));
            }
        }
        assert(!fs::exists(output));
    }
    assert(fs::file_size(output) > 600000);

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(cpu);
}

int main(int argc, char ** argv) {
    if (argc != 2) return 2;
    const auto output = fs::path(argv[1]);
    if (fs::exists(output)) return 2;
    cpu_graph_fixture(output);

    // Publishing again must preserve the preexisting file and data size.
    capture_file unused;
    std::error_code error;
    const auto previous_size = fs::file_size(output);
    assert(!unused.publish(output, error));
    assert(error == std::errc::file_exists && fs::file_size(output) == previous_size);

    // Invalid activations do not count and cannot poison the sums.
    statistics sample;
    const float inputs[] = {2.0f, 3.0f, std::numeric_limits<float>::quiet_NaN(), -1.0f};
    sample.append(inputs, 2, 2);
    assert(sample.rows == 1 && sample.sum_of_squares[0] == 4.0 && sample.sum_of_squares[1] == 9.0);

    std::cout << "DFlash2 draft activation callback, matrix publication, and no-overwrite passed\n";
}

