// Files generated only in the caller's unique temporary directory.
#include "muse-38kn-slot-file.h"
#include <cassert>
#include <cstdio>
#include <fstream>
#include <iostream>

using namespace muse38kn_slot;
namespace fs = std::filesystem;

#ifdef _WIN32
constexpr uint32_t magic = 0x51aff418;
static void write(const fs::path & p, uint32_t version, uint32_t seq = 0) {
    uint32_t v[] = {magic, version, seq};
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char *>(v), sizeof(v));
    f.close();
    assert(f.good());
}
static void expect(const fs::path & p, uint32_t version, uint32_t seq) {
    uint32_t got[3]{};
    std::ifstream f(p, std::ios::binary);
    assert(f.read(reinterpret_cast<char *>(got), sizeof(got)));
    assert(got[0] == magic && got[1] == version && got[2] == seq);
}
template<class F> static void rejected(F fn) {
    bool rejected = false;
    try { fn(); } catch (const std::runtime_error &) { rejected = true; }
    assert(rejected);
}

int wmain(int argc, wchar_t * argv[]) {
    assert(argc == 2);
    const auto folder = fs::path(argv[1]) / (L"\u6d4b\u8bd5-" + name_for(new_object_id()));
    assert(fs::create_directory(folder));
    const auto slot = folder / L"saved-\u03b1.bin";
    const auto lock = fs::path(slot.native() + L".muse-saving");
    const auto other = folder / L"other.bin";
    // Two independent server writers cannot both reserve the same destination.
    {
        staged_file a(slot, magic);
        rejected([&]{ staged_file b(slot, magic); });
        write(a.path(), shared_version);
        write(slot, shared_version - 1, 11);
        rejected([&]{ a.publish(true); });
    }
    assert(!fs::exists(lock));
    expect(slot, shared_version - 1, 11);
    rejected([&]{ staged_file a(slot, magic); });
    assert(!fs::exists(lock));
    assert(fs::remove(slot));
    // Even a matching new file must not be overwritten if it was absent.
    {
        staged_file a(slot, magic);
        write(a.path(), shared_version);
        write(slot, shared_version, 22);
        rejected([&]{ a.publish(true); });
    }
    expect(slot, shared_version, 22);
    // Replacing an existing file by an identically shaped file changes its ID.
    {
        staged_file a(slot, magic);
        write(a.path(), shared_version);
        write(other, shared_version, 33);
        assert(MoveFileExW(other.c_str(), slot.c_str(), MOVEFILE_REPLACE_EXISTING));
        rejected([&]{ a.publish(true); });
    }
    expect(slot, shared_version, 33);
    // Neither invalid staged data nor externally deleted originals can publish.
    {
        staged_file a(slot, magic);
        write(a.path(), shared_version - 1);
        rejected([&]{ a.publish(true); });
        write(a.path(), shared_version);
        assert(fs::remove(slot));
        rejected([&]{ a.publish(true); });
    }
    assert(!fs::exists(slot));
    for (uint32_t i : {44, 55}) {
        {
            staged_file outer(slot, magic);
            {
                staged_file inner(outer.path(), magic);
                write(inner.path(), shared_version, i);
                inner.publish(true);
            }
            outer.publish(true);
        }
        expect(slot, shared_version, i);
        assert(!fs::exists(lock));
    }
    // Existing lock files of unrelated origin are preserved.
    write(lock, shared_version - 1, 66);
    rejected([&]{ staged_file a(slot, magic); });
    expect(lock, shared_version - 1, 66);
    assert(fs::remove(lock) && fs::remove(slot));
    assert(fs::is_empty(folder) && fs::remove(folder));
    std::cout << "38k-next snapshot publication checks passed\n";
}
#else
int main() { return 0; }
#endif
