#include "muse-38j-recycle.h"

#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace {
constexpr int vocab_size = 64;
int compact_reads = 0;
std::vector<int> raw_reads;
float fixture_logits[4][vocab_size]{};
bool missing_reference = false;

void check(bool result, const char * message) {
    if (!result) {
        std::fprintf(stderr, "Muse 38j recycling test failed: %s\n", message);
        std::exit(1);
    }
}

void flag(const char * key, const char * value = "1") {
#ifdef _WIN32
    check(_putenv_s(key, value) == 0, "set test flag");
#else
    check(setenv(key, value, 1) == 0, "set test flag");
#endif
}
}

const llama_model * llama_get_model(const llama_context *) {
    return nullptr;
}

const llama_vocab * llama_model_get_vocab(const llama_model *) {
    return nullptr;
}

int32_t llama_vocab_n_tokens(const llama_vocab *) {
    return vocab_size;
}

bool llama_muse_deferred_logits(const llama_context *) {
    return false;
}

const muse_compact::row * llama_muse_candidates(llama_context *, int, bool *) {
    ++compact_reads;
    return nullptr;
}

float * llama_get_logits_ith(llama_context *, int32_t row) {
    raw_reads.push_back(row);
    return !missing_reference && row >= 0 && row < 4 ? fixture_logits[row] : nullptr;
}

void ggml_abort(const char * file, int line, const char * format, ...) {
    std::fprintf(stderr, "ggml assertion at %s:%d: ", file, line);
    std::va_list args;
    va_start(args, format);
    std::vfprintf(stderr, format, args);
    va_end(args);
    std::fputc('\n', stderr);
    std::exit(std::strstr(format, "Muse 38j recycle top4 validation") ? 42 : 1);
}

int main(int argc, char ** argv) {
    using namespace muse38j;
    flag("MUSE_38J");
    const char * mode = argc > 1 ? argv[1] : "validate";
    if (std::strcmp(mode, "disabled") == 0) {
        flag("MUSE_38J_RECYCLE", "0");
        flag("MUSE_38J_VALIDATE");
        check(!muse_recycle::enabled() && !muse_recycle::validation(), "recycle flag is independently opt-in");
        recycle_cache cache;
        const int path[] = {0};
        const llama_token input[] = {12};
        const muse_recycle::top_row device[] = {{2, {{2, 3.f}, {3, 2.f}}}};
        cache.observe_path(nullptr, path, input, {0}, {2}, device, false);
        check(cache.empty() && compact_reads == 0 && raw_reads.empty(), "disabled feature never inspects target outputs");
        return 0;
    }
    const bool validate = std::strcmp(mode, "live") != 0;
    flag("MUSE_38J_RECYCLE");
    flag("MUSE_38J_VALIDATE", validate ? "1" : "0");
    check(muse_recycle::enabled() && muse_recycle::validation() == validate, "flag activation");

    const float masked = -std::numeric_limits<float>::infinity();
    float scores[] = {masked, 1.f, 3.f, 3.f, 2.f, -20.f, 0.f};
    const auto top = recycle_from_logits(scores, 7);
    check(valid_recycle_row(top, 7) && top.count == 4, "finite exact top four");
    check(top.data[0].id == 2 && top.data[1].id == 3 &&
          top.data[2].id == 4 && top.data[3].id == 1, "score and tie order");

    muse_compact::row candidates{5, {{4, 2.f}, {1, 1.f}, {3, 3.f}, {6, 0.f}, {2, 3.f}}};
    check(same_recycle_row(top, recycle_from_compact(candidates, 7)), "compact superset matches full row");
    candidates.count = muse_compact::capacity + 1;
    check(recycle_from_compact(candidates, 7).count == 0, "discard overflowed compact row");
    scores[6] = std::numeric_limits<float>::quiet_NaN();
    check(recycle_from_logits(scores, 7).count == 0, "discard NaN row");
    scores[6] = std::numeric_limits<float>::infinity();
    check(recycle_from_logits(scores, 7).count == 0, "discard infinite maximum");
    auto duplicate = top;
    duplicate.data[2].id = top.data[0].id;
    check(!valid_recycle_row(duplicate, 7), "discard duplicate ID");

    recycle_cache cache;
    check(cache.empty() && !cache.lookup(12), "fresh request");
    cache.observe(12, 2, top, vocab_size);
    const auto * entry = cache.lookup(12);
    check(entry && entry->count == 3, "capture bounded runner-up set");
    check(entry->alternatives[0].id == 3 && entry->alternatives[1].id == 4 && entry->alternatives[2].id == 1,
          "skip accepted token and retain runner-ups");
    check(entry->alternatives[0].prior <= .22 && entry->alternatives[0].prior > entry->alternatives[1].prior &&
          entry->alternatives[1].prior > entry->alternatives[2].prior && entry->alternatives[2].prior > 0,
          "bounded priors attenuate with rank and logit gap");
    check(!cache.lookup(13), "exact predecessor key");
    ggml_muse_38j_recycle_entry snapshot[GGML_MUSE_38J_MAX_RECYCLE]{};
    check(cache.snapshot(snapshot, GGML_MUSE_38J_MAX_RECYCLE) == 1 &&
          snapshot[0].predecessor == 12 && snapshot[0].count == 3 &&
          snapshot[0].token[0] == entry->alternatives[0].id &&
          snapshot[0].prior[0] == entry->alternatives[0].prior,
          "GPU snapshot preserves live ID and prior");
    check(cache.snapshot(snapshot, 0) == -1, "insufficient GPU snapshot capacity triggers fallback");
    for (int i = 0; i < 64; ++i) cache.observe(13, 3, {}, vocab_size);
    check(cache.empty() && !cache.lookup(12), "expire stale alternatives");

    const int path[] = {0, 2, 0, 0};
    const llama_token input[] = {12, 2, 0, 0};
    muse_recycle::top_row device[] = {top, top, top, {}};
    const std::vector<int> indices{2, 1, 3, 0};
    const std::vector<llama_token> accepted{2, 3};
    for (const int row : {2, 3}) {
        std::fill_n(fixture_logits[row], vocab_size, masked);
        const float reference[] = {masked, 1.f, 3.f, 3.f, 2.f, -20.f, 0.f};
        std::copy_n(reference, std::size(reference), fixture_logits[row]);
    }
    if (std::strcmp(mode, "mismatch") == 0) {
        device[2].data[1].logit = 2.5f;
    }
    if (std::strcmp(mode, "missing_gpu") == 0) {
        device[2] = {};
    }
    if (std::strcmp(mode, "invalid_gpu") == 0) {
        device[2].data[1].id = vocab_size;
    }
    missing_reference = std::strcmp(mode, "missing_reference") == 0;
    cache.observe_path(nullptr, path, input, indices, accepted, device, true);
    check(cache.lookup(12) && cache.lookup(2) && !cache.lookup(0), "learn only from committed path");
    check(compact_reads == 0, "deferred path bypasses compact host data");
    if (validate) {
        check(raw_reads == std::vector<int>{2, 3}, "validation fetches only the accepted output rows");
    } else {
        check(raw_reads.empty(), "normal deferred receipt never loads host logits");
        const muse_recycle::top_row missing[4]{};
        cache.observe_path(nullptr, path, input, indices, accepted, missing, true);
        check(raw_reads.empty(), "missing deferred result does not load host logits outside validation");
    }
    cache.clear();
    check(cache.empty() && !cache.lookup(12) && !cache.lookup(2), "request reset removes learned alternatives");
}
