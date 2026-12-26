"""Additional code questions fixed after 38c was built. Expected answers never enter the prompt."""

# Each case is (id, question, answer, reasoning, evidence in clean 88405c1af).
CASES = (
    (
        "aliases",
        "Which two aliases does the request schema register for n_predict? Give both names in registration order, separated by one space.",
        "max_completion_tokens max_tokens",
        False,
        "tools/server/server-schema.cpp 45-48",
    ),
    (
        "heartbeat",
        "For SSE pings, what is the default interval in seconds in common_params and which value disables pings in the request schema? Give two space-separated integers in that order.",
        "30 -1",
        False,
        "common/common.h 662 and tools/server/server-schema.cpp 41-43",
    ),
    (
        "reduction",
        "Start with a default common_params. Print fit_params_min_ctx before any handlers and after running the --ctx-size handler with zero. Give the initial integer and the literal C++ constant used for the assignment, separated by one space.",
        "4096 UINT32_MAX",
        True,
        "common/common.h 512 and common/arg.cpp 1630-1639",
    ),
    (
        "breaker",
        "Start a fresh process. Pass --dry-sequence-breaker four times, with alpha, beta, none, gamma, in order. How many entries remain in dry_sequence_breakers and what is the last entry? Give just the count and last entry separated by a space.",
        "1 gamma",
        True,
        "common/arg.cpp 2153-2175",
    ),
    (
        "buffers",
        "From C++ defaults, run only --dry-penalty-last-n 97 and --repeat-last-n 17 in that order. Give dry_penalty_last_n, penalty_last_n and the capacity passed to the sampler's prev ring buffer. Return three integers separated by spaces.",
        "97 17 64",
        True,
        "common/common.h 239, common/arg.cpp 2070-2078, 2143-2151 and common/sampling.cpp 447",
    ),
    (
        "sampler",
        "In the branch that appends a greedy sampler or a distribution sampler, let the last sampler be TOP_K, top_k be 1 and n_probs be 3. Repeat with n_probs 0. Return just the two selected initializer function names separated by a space, in that order.",
        "llama_sampler_init_dist llama_sampler_init_greedy",
        True,
        "common/sampling.cpp 411-414",
    ),
    (
        "cache",
        "For --cache-ram, what is the C++ default limit in MiB and which boolean field is set to true by that option's handler? Return the number and the unqualified member name separated by a space.",
        "8192 cache_ram_explicit",
        False,
        "common/common.h 670-671 and common/arg.cpp 1707-1714",
    ),
    (
        "absent",
        "Does common/arg.cpp register the exact flag --spec-draft-n-batch-hard-limit? Return the bound environment variable or NOT_FOUND if absent.",
        "NOT_FOUND",
        False,
        "exact flag absent in common/arg.cpp",
    ),
    (
        "env",
        "Prepare a deployment checklist. Give the environment variable bindings for --ctx-size, --batch-size, --ubatch-size, --spec-draft-n-ubatch, --checkpoint-min-step and --cache-ram in that order. Print only the six environment variable names, separated by spaces.",
        "LLAMA_ARG_CTX_SIZE LLAMA_ARG_BATCH LLAMA_ARG_UBATCH LLAMA_ARG_SPEC_DRAFT_N_UBATCH LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT LLAMA_ARG_CACHE_RAM",
        False,
        "common/arg.cpp 1639, 1665, 1672, 4247, 1705, 1714",
    ),
    (
        "manifest",
        "Prepare a configuration diff. Give the C++ defaults in common_params for n_ctx, n_batch, n_ubatch, n_parallel, n_predict, n_keep, sse_ping_interval, n_cache_reuse, n_ctx_checkpoints, checkpoint_min_step and cache_ram_mib. Return only eleven integers, space separated, in the order asked.",
        "0 2048 512 1 -1 0 30 0 32 8192 8192",
        False,
        "common/common.h 483-489 and 662-671",
    ),
)


def extend(request, source_questions, original):
    """Reuse the exact template delimiters from the eight historical cases."""
    _, _, _, _, _, first = original[0]
    if not first or len(original) != len(source_questions.QUESTIONS):
        raise ValueError("Expected the historical C++ template")

    def encode(text):
        return request("tokenize", dict(content="Question\n" + text, parse_special=False, add_special=False))[
            "tokens"
        ]

    endings = {}
    for key, question, _, reasoning, _, suffix in original:
        start = encode(question)
        ending = suffix[len(start) :]
        if not ending or suffix[: len(start)] != start or endings.setdefault(reasoning, ending) != ending:
            raise ValueError(f"Unexpected source question envelope for {key}")
    return [
        ("audit-" + key, text, answer, reasoning, evidence, encode(text) + endings[reasoning])
        for key, text, answer, reasoning, evidence in CASES
    ]
