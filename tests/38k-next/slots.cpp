#include "muse-38kn-slot-io.h"
#include "muse-38kn-slot-appendix.h"
#include "muse-38kn-slot-api.h"
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable: 4244 4267)
#endif
#include "muse-38kn-slot-validate.h"
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

#include <array>
#include <cassert>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <utility>
#include <vector>

using namespace muse38kn_slot;

struct memory_file {
    std::vector<uint8_t> bytes;
    size_t pos = 0;

    size_t tell() const { return pos; }
    size_t size() const { return bytes.size(); }

    void write_raw(const void * source, size_t count) {
        const auto * p = static_cast<const uint8_t *>(source);
        assert(pos == bytes.size());
        bytes.insert(bytes.end(), p, p + count);
        pos += count;
    }

    void read_raw(void * destination, size_t count) {
        assert(pos <= bytes.size() && count <= bytes.size() - pos);
        std::memcpy(destination, bytes.data() + pos, count);
        pos += count;
    }

    uint32_t read_u32() {
        uint32_t word = 0;
        read_raw(&word, sizeof(word));
        return word;
    }

    void write_u32(uint32_t word) {
        write_raw(&word, sizeof(word));
    }

    void seek(size_t offset, int whence) {
        assert(whence == SEEK_SET && offset <= bytes.size());
        pos = offset;
    }
};

template<typename Fn>
static void rejects(Fn fn) {
    bool rejected = false;
    try {
        fn();
    } catch (const std::runtime_error &) {
        rejected = true;
    }
    assert(rejected);
}

static void test_stream() {
    std::vector<uint8_t> shared(2 * comparison_block + 17, 29);
    shared.front() = 73;
    shared.back() = 43;
    const view anchor{shared.data(), shared.size()};
    std::vector<uint8_t> current = shared;
    current[comparison_block + 7] = 101;
    assert(matching_prefix(current.data(), current.size(), anchor, {0, shared.size()}) == comparison_block);
    assert(matching_prefix(current.data(), current.size(), anchor, {shared.size() + 1, 1}) == 0);
    assert(matching_prefix(shared.data() + 9, shared.size() - 9, anchor, {9, shared.size() - 9}) == shared.size() - 9);

    memory_file file;
    constexpr std::array<uint8_t, 5> metadata{3, 4, 5, 6, 7};
    constexpr std::array<uint8_t, 3> tail{9, 10, 11};
    constexpr std::array<uint8_t, 4> appendix{13, 14, 15, 16};

    writer<memory_file> output(file);
    output.write(metadata.data(), 1);
    output.write(metadata.data() + 1, metadata.size() - 1);
    assert(output.logical_size() == metadata.size());
    output.reference({1, comparison_block});
    output.write(tail.data(), tail.size());
    output.finish();
    const size_t payload = file.tell();
    assert(payload < 128);
    file.write_raw(appendix.data(), appendix.size());

    file.seek(0, SEEK_SET);
    reader<memory_file> preflight(file, anchor, 1);
    preflight.validate_records();
    assert(file.tell() == payload);

    file.seek(0, SEEK_SET);
    reader<memory_file> input(file, anchor, 1);
    uint8_t pair[2] = {};
    input.read(pair, 2);
    assert(pair[0] == metadata[0] && pair[1] == metadata[1]);
    std::vector<uint8_t> restored(comparison_block + 3 + tail.size());
    input.read(restored.data(), restored.size());
    assert(std::memcmp(restored.data(), metadata.data() + 2, 3) == 0);
    assert(std::memcmp(restored.data() + 3, shared.data() + 1, comparison_block) == 0);
    assert(std::memcmp(restored.data() + 3 + comparison_block, tail.data(), tail.size()) == 0);
    input.finish();
    assert(file.tell() == payload && input.logical_size() == metadata.size() + comparison_block + tail.size());
    std::array<uint8_t, 4> copy{};
    file.read_raw(copy.data(), copy.size());
    assert(copy == appendix);

    file.seek(0, SEEK_SET);
    reader<memory_file> premature(file, anchor, 1);
    premature.read(pair, 2);
    rejects([&]{ premature.finish(); });

    file.seek(0, SEEK_SET);
    reader<memory_file> separate(file, anchor, 1);
    std::array<uint8_t, 5> meta{};
    separate.read(meta.data(), meta.size());
    const extent reused = separate.read(restored.data(), comparison_block);
    assert(meta == metadata && reused.offset == 1 && reused.size == comparison_block);
    separate.skip(tail.size());
    separate.finish();
    assert(file.tell() == payload);

    file.seek(0, SEEK_SET);
    reader<memory_file> skipped(file, anchor, 1);
    skipped.skip(metadata.size() + comparison_block + tail.size());
    skipped.finish();
    assert(file.tell() == payload);
}

static void test_malformed() {
    const std::array<uint8_t, 96> bytes{};
    const view anchor{bytes.data(), bytes.size()};

    const auto rejects_record = [&](record bad) {
        memory_file file;
        file.write_raw(&bad, sizeof(bad));
        const record end{0, inline_offset};
        file.write_raw(&end, sizeof(end));
        file.seek(0, SEEK_SET);
        reader<memory_file> input(file, anchor, 24);
        rejects([&]{ input.validate_records(); });
    };
    rejects_record({0, 0});
    rejects_record({1, 23});
    rejects_record({4, 94});
    rejects_record({max_payload + 1, inline_offset});
    rejects_record({std::numeric_limits<uint64_t>::max(), 24});
    rejects_record({17, inline_offset});

    memory_file truncated;
    const record valid{72, 24};
    truncated.write_raw(&valid, sizeof(valid));
    truncated.seek(0, SEEK_SET);
    reader<memory_file> missing_end(truncated, anchor, 24);
    rejects([&]{ missing_end.validate_records(); });

    std::array<uint8_t, 4> dst{};
    rejects([&]{ anchor.copy(dst.data(), bytes.size(), dst.size()); });
    const view faulty{bytes.data(), bytes.size(), [](void *, const void *, size_t) { return false; }};
    rejects([&]{ faulty.copy(dst.data(), 0, 4); });
}

static void test_appendices() {
    const identity stock{777, 470, 24, 700, 112, 0};
    const identity calibrated{777, 471, 24, 700, 112, 1};
    const appendix_policy stock_restore{true, true, stock};
    const appendix_policy calibrated_restore{true, true, calibrated};
    const appendix_policy unknown_draft{true, true, {}};
    const appendix_policy portable{false, true, {}};
    const appendix_policy old_runtime{false, false, {}};

    assert(stock_restore.version() == identified_appendix);
    assert(stock_restore.write_draft());
    assert(stock_restore.use_draft(identified_appendix, stock));
    assert(!stock_restore.use_draft(identified_appendix, calibrated));
    assert(!calibrated_restore.use_draft(identified_appendix, stock));
    assert(!unknown_draft.use_draft(identified_appendix, {}));
    assert(!unknown_draft.write_draft());
    assert(!portable.write_draft());
    assert(!portable.use_draft(legacy_appendix, {}));
    assert(!calibrated_restore.use_draft(legacy_appendix, {}));
    assert(old_runtime.write_draft());
    assert(old_runtime.use_draft(legacy_appendix, {}));

    std::ostringstream bytes(std::ios::binary);
    size_t written = 0;
    assert(write_draft_identity(bytes, stock, written));
    const auto write_blob = [&](const char * data) {
        const uint64_t size = std::strlen(data);
        bytes.write(reinterpret_cast<const char *>(&size), sizeof(size));
        bytes.write(data, size);
        written += sizeof(size) + static_cast<size_t>(size);
    };
    write_blob("target retained");
    write_blob("stock draft");
    write_blob("spec data");
    write_blob("next checkpoint target retained");
    assert(written == bytes.str().size());
    std::istringstream input(bytes.str(), std::ios::binary);
    identity loaded;
    size_t used = 0;
    assert(read_draft_identity(input, loaded, written, used));
    assert(loaded == stock);
    const bool keep = calibrated_restore.use_draft(identified_appendix, loaded);
    assert(!keep);
    std::string dst;
    assert(read_draft_blob(input, dst, written, used, true) && dst == "target retained");
    assert(read_draft_blob(input, dst, written, used, keep) && dst.empty());
    assert(read_draft_blob(input, dst, written, used, keep) && dst.empty());
    assert(read_draft_blob(input, dst, written, used, true) && dst == "next checkpoint target retained");
    assert(used == written);

    std::istringstream truncated(bytes.str().substr(0, 5), std::ios::binary);
    used = 0;
    assert(!read_draft_identity(truncated, loaded, 5, used));
}

class test_cell_io : public llama_io_read_i {
public:
    explicit test_cell_io(memory_file & file) : file(file) {}

    void read(void * dst, size_t size) override {
        require(file.tell() <= file.size() && size <= file.size() - file.tell(), "fixture truncated");
        file.read_raw(dst, size);
    }

    void read_tensor(ggml_tensor *, size_t, size_t) override {
        throw std::logic_error("preflight applied KV data");
    }

    size_t n_bytes() override { return file.tell(); }

private:
    memory_file & file;
};

static void test_preflight() {
    bool touched = false;
    bool callback_seen = false;
    const restore_options options{
        &touched,
        [](const llama_token * tokens, size_t count, void * state) {
            *static_cast<bool *>(state) = true;
            return count == 2 && tokens[0] >= 0 && tokens[1] >= 0;
        },
        &callback_seen,
        true,
    };

    const llama_token bad_prompt[] = {0, -3};
    assert(!options.valid(bad_prompt, 2) && callback_seen && !touched);

    memory_file file;
    const auto write_cell = [&file](llama_pos pos, llama_token tok, llama_seq_id seq, uint32_t count) {
        const llama_kv_cell_ext ext{0, 0, tok};
        file.write_raw(&pos, sizeof(pos));
        file.write_raw(&count, sizeof(count));
        file.write_raw(&ext, sizeof(ext));
        file.write_raw(&seq, sizeof(seq));
    };
    write_cell(0, 7, 0, 1);
    write_cell(2, LLAMA_TOKEN_NULL, 0, 1);
    file.seek(0, SEEK_SET);
    test_cell_io input(file);
    validate_text_cells(input, 2, 3, 8, true);
    assert(file.tell() == file.size() && !touched);

    const auto bad_cells = [&](llama_pos pos, llama_token tok, llama_seq_id seq, uint32_t count) {
        file.bytes.clear();
        file.pos = 0;
        write_cell(0, 0, 0, 1);
        write_cell(pos, tok, seq, count);
        file.seek(0, SEEK_SET);
        rejects([&]{ validate_text_cells(input, 2, 3, 8, true); });
        assert(!touched);
    };
    bad_cells(-1, 3, 0, 1);
    bad_cells(3, 3, 0, 1);
    bad_cells(0, 3, 0, 1);
    bad_cells(2, 8, 0, 1);
    bad_cells(2, 3, 1, 1);
    bad_cells(2, 3, 0, 2);

    const llama_token valid_prompt[] = {0, 3};
    assert(options.valid(valid_prompt, 2) && !touched);
    options.begin_target_restore();
    assert(touched);
}

#if defined(_WIN32)
struct test_dir {
    explicit test_dir(const char * parent) : dir(normalize(parent) / name_for(new_object_id())) {
        assert(CreateDirectoryW(dir.c_str(), nullptr));
    }
    ~test_dir() { RemoveDirectoryW(dir.c_str()); }
    std::filesystem::path dir;
};

static void write_file(const std::filesystem::path & path, const void * bytes, size_t size) {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file.write(static_cast<const char *>(bytes), size);
    assert(file.good());
}

static void test_identity() {
    const identity model{0, 11, 12, 13, 14};
    llama_cparams params{};
    params.ctx_type = LLAMA_CONTEXT_TYPE_DEFAULT;
    params.n_ctx_seq = 1 << 20;
    params.n_seq_max = 1;
    params.causal_attn = true;
    params.rope_freq_base = 10000.0f;
    params.rope_freq_scale = 1.0f;
    params.kv_quantized = true;
    const auto saved = context_identity(model, params);
    assert(!saved.empty());

    memory_file file;
    write_identity(file, saved);
    file.seek(0, SEEK_SET);
    read_identity(file, context_identity(model, params));
    assert(file.tell() == file.size());

    auto different_model = model;
    different_model[1]++;
    file.seek(0, SEEK_SET);
    rejects([&]{ read_identity(file, context_identity(different_model, params)); });

    params.rope_freq_scale = 0.75f;
    file.seek(0, SEEK_SET);
    rejects([&]{ read_identity(file, context_identity(model, params)); });

    params.n_seq_max = 2;
    assert(context_identity(model, params).empty());
    file.seek(0, SEEK_SET);
    rejects([&]{ read_identity(file, context_identity(model, params)); });
}

static void test_files(const char * parent) {
    test_dir fixture(parent);
    const auto dir = fixture.dir;
    const auto support = dir / support_dirname;
    const auto slot = dir / L"slot.bin";
    constexpr uint32_t slot_magic = 0x12345678;
    const std::array<uint32_t, 2> legacy{slot_magic, shared_version - 1};
    const std::array<uint32_t, 2> modern{slot_magic, shared_version};
    assert(compatible_destination(slot, slot_magic));
    write_file(slot, legacy.data(), sizeof(legacy));
    assert(!compatible_destination(slot, slot_magic));

    const auto replacement = dir / L"replacement.bin";
    {
        staged_file staged(replacement);
        const auto temp = staged.path();
        write_file(temp, modern.data(), sizeof(modern));
        assert(!std::filesystem::exists(replacement));
        staged.publish(false);
        assert(staged.is_published() && !std::filesystem::exists(temp));
    }
    assert(compatible_destination(replacement, slot_magic));
    {
        staged_file failed(replacement);
        const auto temp = failed.path();
        assert(std::filesystem::exists(temp));
        rejects([&]{ failed.publish(false); });
    }
    assert(compatible_destination(replacement, slot_magic));
    {
        mapped_file mapped(replacement);
        auto data = mapped.bytes();
        assert(data.size == sizeof(modern) && data.equal(modern.data(), 0, sizeof(modern)));
        assert(!MoveFileExW(replacement.c_str(), (dir / L"unexpected.bin").c_str(), 0));
        assert(!DeleteFileW(replacement.c_str()));
    }

    const auto id = new_object_id();
    const auto base = anchor_file::anchor_path(support, id);
    {
        directory_lock lock(support, true);
        std::vector<uint8_t> bytes(anchor_file::header_size + 37, 0x36);
        const std::array<uint32_t, 2> header{anchor_magic, anchor_version};
        std::memcpy(bytes.data(), header.data(), sizeof(header));
        std::memcpy(bytes.data() + sizeof(header), id.data(), id.size());
        staged_file staged(base);
        write_file(staged.path(), bytes.data(), bytes.size());
        staged.publish(false);
        anchor_file anchor(support, id);
        assert(anchor.object() == id && anchor.identity().index != 0);
        assert(anchor.bytes().equal(bytes.data(), 0, bytes.size()));
        assert(anchor.identity().length == bytes.size());
        rejects([&]{ anchor_file absent(support, new_object_id()); });
    }
    assert(DeleteFileW(base.c_str()));
    assert(RemoveDirectoryW(support.c_str()));
    assert(DeleteFileW(replacement.c_str()));
    assert(DeleteFileW(slot.c_str()));
}
#endif

int main(int argc, const char * argv[]) {
    test_stream();
    test_malformed();
    test_appendices();
    test_preflight();
#if defined(_WIN32)
    assert(argc == 2);
    test_identity();
    test_files(argv[1]);
#else
    (void)argc;
    (void)argv;
#endif
    std::cout << "38k-next shared slot format and publication checks passed\n";
}
