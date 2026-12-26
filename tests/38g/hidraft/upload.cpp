#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "muse-hidraft-pages.h"

#include <array>
#include <cassert>
#include <cstring>

int main() {
    auto * backend = ggml_backend_cuda_init(0);
    assert(backend);
    auto * device = ggml_backend_get_device(backend);
    const auto host_type = ggml_backend_dev_host_buffer_type(device);
    assert(host_type);
    const auto row_size = ggml_row_size(GGML_TYPE_Q8_0, 32);
    constexpr int ring = 32;
    constexpr int tail = 16;
    auto * pinned = ggml_backend_buft_alloc_buffer(host_type, tail * row_size);
    assert(pinned && ggml_backend_buffer_get_type(pinned) == host_type);
    auto * host = static_cast<uint8_t *>(ggml_backend_buffer_get_base(pinned));
    auto * uploaded = ggml_backend_event_new(device);
    assert(uploaded);
    std::array<ggml_backend_buffer_t, 2> downloads{};
    std::array<ggml_backend_event_t, 2> downloaded{};
    for (size_t i = 0; i < downloads.size(); ++i) {
        downloads[i] = ggml_backend_buft_alloc_buffer(host_type, row_size);
        assert(downloads[i] && ggml_backend_buffer_get_type(downloads[i]) == host_type);
        downloaded[i] = ggml_backend_event_new(device);
        assert(downloaded[i]);
    }

    auto * ctx = ggml_init({1024 * 1024, nullptr, true});
    assert(ctx);
    auto * kv = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 32, ring + tail);
    auto * idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 2);
    auto * retrieved = ggml_get_rows(ctx, kv, idx);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, retrieved);
    auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    assert(buffer);
    const int32_t indices[]{ring, ring + tail - 1};
    ggml_backend_buffer_clear(buffer, 0);
    ggml_backend_tensor_set(idx, indices, 0, sizeof(indices));

    muse_hidraft::archive archive(row_size);
    const ggml_fp16_t one = ggml_fp32_to_fp16(1.0f);
    std::array<float, 64> output{};
    for (uint8_t cycle = 1; cycle <= 4; ++cycle) {
        if (cycle > 1) {
            ggml_backend_event_synchronize(uploaded);
        }
        const unsigned slot = (cycle - 1) % downloads.size();
        auto * capture = static_cast<uint8_t *>(ggml_backend_buffer_get_base(downloads[slot]));
        if (cycle > downloads.size()) {
            ggml_backend_event_synchronize(downloaded[slot]);
            for (size_t i = sizeof(one); i < row_size; ++i) {
                assert(capture[i] == cycle - downloads.size());
            }
        }
        for (int i = 0; i < tail; ++i) {
            const int32_t position = muse_hidraft::sample_stride * i;
            auto * raw = archive.acquire(position);
            assert(raw);
            std::memcpy(raw, &one, sizeof(one));
            std::memset(raw + sizeof(one), cycle + i, row_size - sizeof(one));
            archive.publish(position);
        }
        muse_hidraft::archive::positions selected{};
        muse_hidraft::archive::rows source{};
        const int32_t page = 0;
        assert(archive.select(&page, 1, 8192, selected, source) == tail);
        for (int i = 0; i < tail; ++i) {
            std::memcpy(host + i * row_size, source[i], row_size);
        }
        ggml_backend_tensor_set_async(backend, kv, host, ring * row_size, tail * row_size);
        ggml_backend_event_record(uploaded, backend);
        ggml_backend_tensor_get_async(backend, kv, capture, ring * row_size, row_size);
        ggml_backend_event_record(downloaded[slot], backend);
        assert(ggml_backend_graph_compute_async(backend, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get_async(backend, retrieved, output.data(), 0, sizeof(output));
        ggml_backend_synchronize(backend);
        for (int i = 0; i < 32; ++i) {
            assert(output[i] == cycle);
            assert(output[i + 32] == cycle + tail - 1);
        }
    }

    for (size_t i = 0; i < downloads.size(); ++i) {
        ggml_backend_event_free(downloaded[i]);
        ggml_backend_buffer_free(downloads[i]);
    }
    ggml_backend_event_free(uploaded);
    ggml_backend_buffer_free(pinned);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
}
