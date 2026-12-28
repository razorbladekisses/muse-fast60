"""Launch a local text-only Muse server or inspect its command line."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("family", nargs="?", default="iq3", choices=["iq2", "iq3"])
ap.add_argument("profile", nargs="?", help="Default: iq3 38f-fastpp. IQ2: 38c-fastpp, 38c, 38b, 38b-sparse, 38a (1m), standard. IQ3: 38d, 38e, 38f, 38f-fastpp, 38g, 38h, 38i, 38j or 38k (GSQ-RCO), standard (UD).")
ap.add_argument("--models", type=Path, required=True)
ap.add_argument("--server", type=Path)
ap.add_argument("--key-file", type=Path)
ap.add_argument("--slot-save-path", type=Path, help="Existing local directory for explicit slot save and restore requests")
ap.add_argument("--port", type=int, default=8080)
ap.add_argument("--devices", help="CUDA_VISIBLE_DEVICES in main,draft GPU order")
ap.add_argument("--dry-run", action="store_true")
ap.add_argument("--verify-runtime", action="store_true", help="Check the selected server and DLLs during a dry run")
ap.add_argument("--verify", action="store_true", help="Hash models even in dry run")
ap.add_argument("--adaptive-refresh", nargs="?", const="on", choices=("on", "off", "pages", "checks"),
                help="38c, 38d, 38e, 38f, 38g, 38h, 38i, 38j and 38k. Prioritize unique source pages and check full history at ambiguous copies. "
                     "Use pages or checks to isolate one component.")
ap.add_argument("--long-cache", metavar="MODE", help="IQ2 1m only. Choose q4, recent, async, hybrid, sparse, 38b, 38b-sparse, 38c, fast, full, dense, recall, question")
ap.add_argument("--gsq-control", action="store_true", help="Run the 38d target with the original 38c runtime settings.")
ap.add_argument("--gsq-audit", action="store_true",
                help="38f, 38g, 38h, 38i, 38j and 38k. Log unique verification, prefill and paired FFN dispatches for coverage.py.")
ap.add_argument("--gsq-exclude", metavar="TYPES",
                help="38f, 38g, 38h, 38i, 38j and 38k. Keep the 38d path for these comma-separated target quantization formats.")
# An experimental profile may disable each component without changing other profiles.
g_features = frozenset("hidraft budget register maskfree graph commit pages overlap prefill "
                       "tree heads compensate recovery persist mixed".split())
g_group = ap.add_mutually_exclusive_group()
g_group.add_argument("--38g-only", dest="g_only", metavar="LIST",
                     help="Enable only these 38g features (comma-separated), or none for the 38f control.")
g_group.add_argument("--38g-disable", dest="g_disable", metavar="LIST",
                     help="Disable selected 38g features. Choices are " + ", ".join(sorted(g_features)))
ap.add_argument("--38g-tree-rows", dest="g_rows", choices=(16, 24, 32), type=int,
                help="Cap the number of target rows in a 38g verification tree.")
h_features = frozenset(("salience", "surprise", "retain", "edit"))
h_group = ap.add_mutually_exclusive_group()
h_group.add_argument("--38h-only", dest="h_only", metavar="LIST",
                     help="Enable selected 38h features, or none for the 38f-fastpp control.")
h_group.add_argument("--38h-disable", dest="h_disable", metavar="LIST",
                     help="Omit selected 38h features. Choices are " + ", ".join(sorted(h_features)))
ap.add_argument("--38h-validate", dest="h_validate", action="store_true",
                help="Check live probe probabilities and packed KV/masks. Adds synchronization, keep off for timing.")
i_features = frozenset(("prefill", "draft", "reuse", "transfer"))
i_group = ap.add_mutually_exclusive_group()
i_group.add_argument("--38i-only", dest="i_only", metavar="LIST",
                     help="Enable selected 38i features, or none for the 38f-fastpp control.")
i_group.add_argument("--38i-disable", dest="i_disable", metavar="LIST",
                     help="Omit selected 38i features. Choices are " + ", ".join(sorted(i_features)))
ap.add_argument("--38i-validate", dest="i_validate", action="store_true",
                help="Check live selection, compact masks and historical KV hits. Adds synchronization, keep off for timing.")
j_features = frozenset("mask paged refresh gpu split fork recycle pool budget second".split())
j_group = ap.add_mutually_exclusive_group()
j_group.add_argument("--38j-only", dest="j_only", metavar="LIST",
                     help="Enable selected 38j features, or none for the 38i control.")
j_group.add_argument("--38j-disable", dest="j_disable", metavar="LIST",
                     help="Omit selected 38j features. Choices are " + ", ".join(sorted(j_features)))
ap.add_argument("--38j-greedy", dest="j_greedy", action="store_true",
                help="Set the server default temperature to zero for the greedy 38j proposal and verification paths. "
                     "An explicit request temperature still takes priority.")
ap.add_argument("--38j-validate", dest="j_validate", action="store_true",
                help="Check live 38j attention and speculative decisions. Adds synchronization and diagnostic work.")
k_features = frozenset("dual groups rerank span fused stream".split())
k_group = ap.add_mutually_exclusive_group()
k_group.add_argument("--38k-only", dest="k_only", metavar="LIST",
                     help="Select 38k additions, or none to use 38i settings on this binary.")
k_group.add_argument("--38k-disable", dest="k_disable", metavar="LIST",
                     help="Omit selected 38k additions. Choices are " + ", ".join(sorted(k_features)))
ap.add_argument("--38k-validate", dest="k_validate", action="store_true",
                help="Validate 38k page routing and inherited 38i execution. Synchronizes the GPU.")
ap.add_argument("--38k-greedy", dest="k_greedy", action="store_true",
                help="Set the 38k server default temperature to zero.")
ap.add_argument("--38k-full-prefill", dest="k_full", action="store_true",
                help="Use all visible mapped KV during prompt ingestion. May be substantially slower.")
ap.add_argument("--38k-next-runtime", dest="k_next_runtime", action="store_true", help=argparse.SUPPRESS)
a = ap.parse_args()
if a.profile is None:
    if a.family != "iq3":
        ap.error("Select an IQ2 profile explicitly")
    a.profile = "38f-fastpp"
cfg = json.loads((root / a.family / "profiles.json").read_text(encoding="utf8"))
if a.family == "iq2":
    if a.profile == "38a":
        a.profile = "1m"
    elif a.profile in ("38b", "38b-sparse", "38c", "38c-fastpp"):
        a.profile = "1m-" + a.profile
if a.profile not in cfg["presets"]:
    ap.error("Choose from " + ", ".join(cfg["presets"]))
selected = cfg["presets"][a.profile]
runtime = selected.get("runtime", a.family)
profile = selected.get("inherits", a.profile)
gsq = a.family == "iq3" and a.profile in ("38d", "38e", "38f", "38f-fastpp", "38g", "38h", "38i", "38j", "38k")
is_38k = gsq and a.profile == "38k"
if a.k_next_runtime and not (is_38k and a.server and a.dry_run):
    ap.error("Use src/38k-next/run.py to configure a 38k-next runtime.")
if not is_38k and (a.k_only is not None or a.k_disable is not None or a.k_validate or a.k_greedy or a.k_full):
    ap.error("38k feature switches require iq3 38k")
is_38j = gsq and a.profile == "38j"
if not is_38j and (a.j_only is not None or a.j_disable is not None or a.j_validate or a.j_greedy):
    ap.error("38j feature switches require iq3 38j")
is_38i = gsq and a.profile == "38i"
is_38h = gsq and a.profile == "38h"
gsq_fastpp = gsq and a.profile in ("38f-fastpp", "38h", "38i", "38j", "38k")
if not is_38h and (a.h_only is not None or a.h_disable is not None or a.h_validate):
    ap.error("38h feature switches require iq3 38h")
if not is_38i and (a.i_only is not None or a.i_disable is not None or a.i_validate):
    ap.error("38i feature switches require iq3 38i")
is_38g = gsq and a.profile == "38g"
if not is_38g and any(x is not None for x in (a.g_only, a.g_disable, a.g_rows)):
    ap.error("38g feature switches require iq3 38g")
if a.gsq_control and (not gsq or a.profile != "38d"):
    ap.error("--gsq-control requires iq3 38d")
if (a.gsq_audit or a.gsq_exclude is not None) and (not gsq or a.profile not in ("38f", "38f-fastpp", "38g", "38h", "38i", "38j", "38k")):
    ap.error("--gsq-audit and --gsq-exclude require iq3 38f, 38f-fastpp, 38g, 38h, 38i, 38j or 38k")
fastpp = a.family == "iq2" and profile == "1m-38c-fastpp"
if gsq or fastpp:
    # GSQ profiles share the IQ2 runtime and use their selected DFlash2 draft.
    cfg = json.loads((root / runtime / "profiles.json").read_text(encoding="utf8"))
    if a.devices and "," in a.devices:
        ap.error(f"{a.profile} uses one CUDA device. Supply one ID with --devices.")
    a.devices = a.devices or "0"
p = cfg["presets"][profile]
if "base" in p:
    if a.long_cache:
        ap.error("This profile already selects its cache mode. Use 1m for custom modes.")
    a.long_cache = p["long_cache"]
    p = cfg["presets"][p["base"]]
if a.long_cache:
    a.long_cache = {"all": "38b-sparse", "38b": "question"}.get(a.long_cache, a.long_cache)
settings = dict(p["env"])
if a.long_cache:
    if runtime != "iq2" or profile not in ("1m", "1m-38b", "1m-38b-sparse", "1m-38c", "1m-38c-fastpp"):
        ap.error("--long-cache is only available for IQ2 1m")
    modes = cfg.get("long_cache", {})
    if a.long_cache not in modes:
        ap.error("Unknown long-cache mode. Choose from " + ", ".join(modes))
    settings.update(modes[a.long_cache])
if fastpp or (gsq and not a.gsq_control):
    settings.update(selected["env"])
if is_38h or is_38i or is_38j or is_38k:
    only, disable, validate, features = (
        (a.k_only, a.k_disable, a.k_validate, k_features) if is_38k else
        (a.j_only, a.j_disable, a.j_validate, j_features) if is_38j else
        (a.i_only, a.i_disable, a.i_validate, i_features) if is_38i else
        (a.h_only, a.h_disable, a.h_validate, h_features)
    )
    prefix = "MUSE_" + a.profile.upper()
    raw = only if only is not None else disable
    if raw is not None:
        chosen = {part.lower().strip() for part in raw.split(",")}
        if chosen == {"none"} and only is not None:
            chosen.clear()
        if not chosen <= features:
            ap.error(f"Select {a.profile} features from " + ", ".join(sorted(features)))
        disabled = features - chosen if only is not None else chosen
        for feature in disabled:
            settings.pop(prefix + "_" + feature.upper())
        if disabled == features:
            settings.pop(prefix)
    if is_38k and a.k_full:
        settings["MUSE_38K"] = settings["MUSE_38K_FULL_PREFILL"] = "1"
    if validate:
        if is_38k:
            settings["MUSE_38I_VALIDATE"] = "1"
        if prefix not in settings:
            ap.error(f"--{a.profile}-validate requires at least one enabled feature")
        settings[prefix + "_VALIDATE"] = "1"
if is_38g:
    enabled = g_features
    selected_list = a.g_only if a.g_only is not None else a.g_disable
    if selected_list is not None:
        names = {part.strip().lower() for part in selected_list.split(",")}
        if names == {"none"} and a.g_only is not None:
            names.clear()
        if names - g_features:
            ap.error("Select 38g features from " + ", ".join(sorted(g_features)))
        enabled = names if a.g_only is not None else g_features - names
    for feature in g_features - enabled:
        settings.pop("MUSE_38G_" + feature.upper())
    if "tree" not in enabled:
        if a.g_rows is not None:
            ap.error("--38g-tree-rows requires the tree feature")
        settings.pop("MUSE_38G_TREE_ROWS")
    elif a.g_rows is not None:
        settings["MUSE_38G_TREE_ROWS"] = str(a.g_rows)
    if not enabled:
        settings.pop("MUSE_38G")
if a.gsq_audit:
    settings["MUSE_38F_AUDIT"] = "1"
if a.gsq_exclude is not None:
    types = {"IQ1_M", "IQ1_S", "IQ2_S", "IQ2_XS", "IQ2_XXS", "IQ3_S", "IQ3_XXS",
             "IQ4_XS", "Q2_0", "Q2_K", "Q3_K", "Q4_K"}
    excluded = {part.strip().upper() for part in a.gsq_exclude.split(",")}
    if not excluded <= types:
        ap.error("--gsq-exclude accepts one or more of " + ", ".join(sorted(types)))
    settings["MUSE_38F_EXCLUDE"] = ",".join(sorted(excluded))
if a.adaptive_refresh is not None:
    if a.long_cache != "38c":
        ap.error("--adaptive-refresh requires IQ2 38c or IQ3 38d/38e/38f/38g/38h/38i/38j/38k")
    if a.adaptive_refresh != "off":
        settings["MUSE_LC_38C_ADAPTIVE_REFRESH"] = "1" if a.adaptive_refresh == "on" else a.adaptive_refresh
    else:
        settings.pop("MUSE_LC_38C_ADAPTIVE_REFRESH", None)
build = a.profile if is_38h or is_38i or is_38j or is_38k else "38g" if is_38g or gsq_fastpp else runtime
default_server = root.parent / ("build-" + build) / "bin/llama-server.exe"
exe = (a.server or default_server).resolve()
if (a.verify_runtime or not a.dry_run) and not exe.is_file():
    ap.error(f"Missing {exe}")
if not a.dry_run and (not a.key_file or not a.key_file.is_file() or not a.key_file.stat().st_size):
    ap.error("Supply a nonempty --key-file")


if a.long_cache and (a.verify_runtime or not a.dry_run):
    import mmap

    libraries = {
        "ggml-cuda.dll": (b"MUSE_LC_SPARSE", b"MUSE_LC_ASYNC", b"MUSE_LC_CPU", b"MUSE_LC_RECENT", b"MUSE_LC_SHARE", b"muse_lc_dirty_v2"),
        "llama.dll": (b"MUSE_LC_Q4", b"muse_lc_dirty_v2"),
    }
    libraries["llama-server-impl.dll"] = (b"MUSE_LC_QUESTION",) if a.long_cache == "question" else ()
    if a.long_cache == "38c":
        libraries["ggml-cuda.dll"] += (b"dense_attention_phase_v1", b"MUSE_LC_38C_EVIDENCE_MAX", b"MUSE_LC_38C_HOT", b"MUSE_LC_38C_REUSE")
        libraries["llama-server-impl.dll"] = (b"dense_attention_phase_v1", b"MUSE_LC_QUESTION", b"MUSE_LC_ADAPT_DRAFT", b"MUSE_LC_DIRECT_HISTORY", b"MUSE_LC_38C_TREE16")
        if settings.get("MUSE_LC_38C_ADAPTIVE_REFRESH"):
            libraries["ggml-cuda.dll"] += (b"dense_attention_refresh_v1",)
            libraries["llama-server-impl.dll"] += (b"dense_attention_refresh_v1", b"MUSE_LC_38C_ADAPTIVE_REFRESH")
        libraries["llama-common.dll"] = (b"Draft prefix index active",)
        if fastpp:
            libraries["ggml-cuda.dll"] += (b"MUSE_38C_FASTPP",)
            libraries["llama.dll"] += (b"MUSE_38C_FASTPP",)
        if gsq and not a.gsq_control:
            libraries["ggml-cuda.dll"] += (b"MUSE_LC_38D_FUSED", b"MUSE_LC_38D_PREFIX", b"Muse LC 38d reusing")
            libraries["llama.dll"] += (b"MUSE_LC_38D_PREFIX", b"MUSE_LC_38D_PREFILL")
            libraries["llama-server-impl.dll"] += (b"MUSE_LC_38D_SAMPLED", b"MUSE_LC_38D_GREEDY")
            if a.profile == "38e":
                libraries["llama.dll"] += (b"muse_38e_set_selector", b"MUSE_38E_SELECTOR")
                libraries["llama-server-impl.dll"] += (b"MUSE_38E_TREE", b"MUSE_38E_SUFFIX",
                                                       b"MUSE_38E_BLOCK", b"MUSE_38E_DIAGNOSTICS")
            if a.profile in ("38f", "38f-fastpp", "38g", "38h", "38i", "38j", "38k"):
                libraries["ggml-cuda.dll"] += (b"MUSE_38F_GSQ", b"Muse 38f paired FFN 16 active",
                                               b"Muse 38f packed verification active", b"Muse 38f shared IQ3 prefill active",
                                               b"MUSE_38F_AUDIT", b"MUSE_38F_EXCLUDE", b"dense-mma", b"few-mma",
                                               b"iq1m-dp4a", b"iq1m-mma", b"iq1m-cublas", b"packed-q4",
                                               b"prefill-iq1m", b"prefill-iq", b"prefill-mma", b"prefill-q4",
                                               b"mixed-pair", b"prefill-pair", b"Muse 38f mixed FFN fusion active")
            if gsq_fastpp:
                libraries["ggml-cuda.dll"] += (b"MUSE_38F_FASTPP", b"MUSE_38G_PREFILL")
                libraries["llama.dll"] += (b"MUSE_38F_FASTPP", b"Muse 38f FastPP mapped prefill active")
            if is_38i or is_38j or is_38k:
                libraries["ggml-cuda.dll"] += (b"muse_38i_prefill_v1", b"MUSE_38I_REUSE", b"MUSE_38I_TRANSFER",
                                               b"Muse 38i sparse selector validated", b"Muse 38i selector reused",
                                               b"historical GPU page cache active")
                libraries["llama.dll"] += (b"muse_38i_draft_question", b"MUSE_38I_PREFILL", b"muse_38i_prefill_v1")
                libraries["llama-common.dll"] += (b"MUSE_38I_DRAFT", b"Muse 38i DFlash question alignment")
                libraries["llama-server-impl.dll"] += (b"MUSE_38I_DRAFT",)
            if is_38k:
                libraries["ggml-cuda.dll"] += (b"MUSE_38K_DUAL", b"MUSE_38K_GROUPS", b"MUSE_38K_RERANK",
                                               b"MUSE_38K_SPAN", b"MUSE_38K_FUSED", b"MUSE_38K_FULL_PREFILL",
                                               b"muse_38k_mapped_io_v1")
                libraries["llama.dll"] += (b"MUSE_38K_STREAM", b"muse_38k_mapped_io_v1")
            if a.k_next_runtime:
                # The next-generation build retains the 38j kernels alongside the 38k ones.
                libraries["ggml-cuda.dll"] += (b"MUSE_38KN_LIVE_TUNE", b"muse_38kn_selector_cache_type_v1")
            if is_38j or a.k_next_runtime:
                libraries["ggml-cuda.dll"] += (b"muse_38j_mask_v1", b"dense_attention_verify_v1",
                                               b"MUSE_38J_PAGED", b"MUSE_38J_SPLIT", b"MUSE_38J_REFRESH",
                                               b"MUSE_38J_GPU", b"muse_38j_lattice_capture_v1",
                                               b"muse_38j_tree_build_v1", b"muse_verify_defer_commit_v1",
                                               b"dense_attention_physical_v1")
                libraries["llama.dll"] += (b"muse_38j_set_selector", b"muse_38j_mask_v1",
                                           b"muse_38j_lattice_scope", b"muse_38j_draft_second")
                libraries["llama-common.dll"] += (b"MUSE_38J_SECOND",)
                libraries["llama-server-impl.dll"] += (b"MUSE_38J_FORK", b"MUSE_38J_RECYCLE", b"MUSE_38J_BUDGET",
                                                       b"MUSE_38J_POOL", b"dense_attention_verify_v1")
            if is_38h:
                libraries["ggml-cuda.dll"] += (b"muse_38h_probe_submit_v1", b"dense_attention_scores_38h_v1",
                                               b"MUSE_38H_RETAIN", b"MUSE_38H_SURPRISE", b"MUSE_38H_VALIDATE",
                                               b"reduce_vocab", b"finish_vocab", b"plan_evidence_pages",
                                               b"Muse 38h sampled log probabilities verified against FP64",
                                               b"Muse 38h verified %d surprise pages")
                libraries["llama.dll"] += (b"muse_38h_prefill", b"MUSE_38H_SALIENCE", b"muse_38h_probe_submit_v1")
                libraries["llama-server-impl.dll"] += (b"muse_38h_prefill", b"MUSE_38H_EDIT")
            if is_38g:
                # Verify the full build even in ablation mode. A DLL set from an
                # earlier profile must fail before a model is hashed or loaded.
                libraries["ggml-cuda.dll"] += (
                    b"muse_tree_visibility_v1", b"muse_38g_hidraft_evidence", b"muse_38g_hidraft_set_request",
                    b"MUSE_38G_GRAPH", b"muse_verify_defer_v1",
                    b"Muse 38g register IQ2_XS dispatch active", b"Muse 38g register IQ4_XS dispatch active",
                    b"MUSE_38G_REGISTER", b"MUSE_38G_PAGES", b"MUSE_38G_HEADS", b"MUSE_38G_COMPENSATE",
                    b"MUSE_38G_MIXED", b"MUSE_38G_PERSIST", b"MUSE_38G_PREFILL")
                libraries["llama.dll"] += (
                    b"muse_38g_hidraft_stage", b"muse_38g_overlap_prepare_batch", b"MUSE_38G_MASKFREE",
                    b"MUSE_38G_PREFILL", b"MUSE_38G_COMMIT")
                libraries["llama-common.dll"] = (b"muse_38g_hidraft_available", b"common_sampler_sample_recover",
                                                 b"common_sampler_muse_accept_gpu_commit")
                libraries["llama-server-impl.dll"] += (
                    b"MUSE_38G_TREE", b"MUSE_38G_BUDGET", b"MUSE_38G_OVERLAP", b"MUSE_38G_RECOVERY",
                    b"Muse 38g deferred greedy commit active", b"Muse 38g overlapped verification batch active",
                    b"Muse 38g predictive verification budget active", b"Muse 38g wide sibling verification committed")
    for filename, required in libraries.items():
        if a.long_cache == "recall" and filename in ("ggml-cuda.dll", "llama.dll"):
            required += (b"muse_lc_terms_v1",)
            if filename == "llama.dll":
                required += (b"MUSE_LC_TERMS",)
        lib = exe.parent / filename
        if not lib.is_file() or not lib.stat().st_size:
            ap.error(f"Missing {lib}. Rebuild {build} with shared CUDA libraries")
        with lib.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as binary:
            missing = [name.decode("ascii") for name in required if binary.find(name) == -1]
            if missing:
                ap.error(f"{lib} lacks required features for {a.profile} ({', '.join(missing)}). Rebuild {build}")
            if is_38k and not a.k_next_runtime and any(binary.find(marker) != -1 for marker in (b"MUSE_38J", b"muse_38j_")):
                ap.error(f"{lib} contains 38j code. Build 38k directly from 38i")
            if binary.find(b"MUSE_TEST_PAD_ROWS") != -1:
                ap.error("Use the production DLL. The separate simulation DLL is for measure.py only")


def model(role):
    spec = selected if role in selected else cfg
    path = a.models.resolve() / spec[role]
    alt = path.parent / "Experimental" / path.name
    if not path.exists() and alt.exists():
        path = alt
    if a.verify or not a.dry_run:
        if not path.is_file() or path.stat().st_size != spec[role + "_size"]:
            ap.error(f"Missing or wrong size {path}")
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != spec[role + "_sha256"]:
                ap.error(f"Wrong SHA256 {path}")
    return str(path)


draft = "fast_draft" if profile in cfg.get("compact_profiles", []) else "draft"
cmd = [str(exe), "-m", model("target"), "-md", model(draft),
       "--host", "127.0.0.1", "--port", str(a.port), "--alias", "muse-glimmer-1.5-30b",
       "--api-key-file", str(a.key_file.resolve()) if a.key_file else "<key-file>",
       "--offline", "--no-webui", "--no-agent", "--no-mmproj", "--no-slots", "--jinja",
       "--reasoning-effort", "low", "--reasoning-budget", str(cfg["reasoning_budget"]),
       "-np", "1", "-fa", "on", "--cache-ram", "0", "--cache-prompt",
       "--no-cache-idle-slots", "-fit", "off", "-lv", "2", *p["args"]]
if a.long_cache == "38c":
    cmd[cmd.index("--spec-draft-n-max") + 1] = str(cfg["presets"]["1m-38c"]["draft_max"])
if (is_38j and a.j_greedy) or (is_38k and a.k_greedy):
    cmd.extend(["--temp", "0"])
wide_prefill = is_38g and "MUSE_38G_PREFILL" in settings
if fastpp or wide_prefill or gsq_fastpp:
    cmd[cmd.index("-b") + 1] = str(selected["batch"])
if fastpp or (gsq and not a.gsq_control):
    tile = "fallback_ubatch" if is_38g and not wide_prefill else "ubatch"
    cmd[cmd.index("-ub") + 1] = str(selected[tile])
if a.slot_save_path is not None:
    snapshot_dir = a.slot_save_path.resolve()
    if not snapshot_dir.is_dir():
        ap.error("--slot-save-path must name an existing directory")
    cmd.extend(["--slot-save-path", str(snapshot_dir)])
env = {k: v for k, v in os.environ.items() if not k.startswith(("MUSE_", "LLAMA_ARG_", "GGML_CUDA_", "LLAMA_KV_"))}
env.update(settings)
if a.long_cache:
    cmd[cmd.index("-lv") + 1] = "4"
    if not a.dry_run:
        label = "38b (question)" if a.long_cache == "question" else a.long_cache
        if fastpp:
            label = "38c-fastpp"
        if gsq:
            label = "38d control" if a.gsq_control else a.profile
        print(f"Long-cache mode {label} on {a.family.upper()} 1m", flush=True)
if a.devices:
    env["CUDA_VISIBLE_DEVICES"] = a.devices
if a.dry_run:
    print(json.dumps(dict(command=cmd, settings=settings, devices=env.get("CUDA_VISIBLE_DEVICES"))))
else:
    raise SystemExit(subprocess.run(cmd, cwd=exe.parent, env=env).returncode)
