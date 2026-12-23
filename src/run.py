"""Launch a local text-only Muse server or inspect its command line."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("family", choices=["iq2", "iq3"])
ap.add_argument("profile", help="IQ2: 38c, 38b, 38b-sparse, 38a (1m), standard. IQ3: 38d, 38e or 38f (GSQ-RCO), standard (UD).")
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
                help="38c, 38d, 38e and 38f. Prioritize unique source pages and check full history at ambiguous copies. "
                     "Use pages or checks to isolate one component.")
ap.add_argument("--long-cache", metavar="MODE", help="IQ2 1m only. Choose q4, recent, async, hybrid, sparse, 38b, 38b-sparse, 38c, fast, full, dense, recall, question")
ap.add_argument("--gsq-control", action="store_true", help="Run the 38d target with the original 38c runtime settings.")
ap.add_argument("--gsq-audit", action="store_true",
                help="38f only. Log unique verification, prefill and paired FFN dispatches for coverage.py.")
ap.add_argument("--gsq-exclude", metavar="TYPES",
                help="38f only. Keep the 38d path for these comma-separated target quantization formats.")
a = ap.parse_args()
cfg = json.loads((root / a.family / "profiles.json").read_text(encoding="utf8"))
if a.family == "iq2":
    if a.profile == "38a":
        a.profile = "1m"
    elif a.profile in ("38b", "38b-sparse", "38c"):
        a.profile = "1m-" + a.profile
if a.profile not in cfg["presets"]:
    ap.error("Choose from " + ", ".join(cfg["presets"]))
selected = cfg["presets"][a.profile]
runtime = selected.get("runtime", a.family)
profile = selected.get("inherits", a.profile)
gsq = a.family == "iq3" and a.profile in ("38d", "38e", "38f")
if a.gsq_control and (not gsq or a.profile != "38d"):
    ap.error("--gsq-control requires iq3 38d")
if (a.gsq_audit or a.gsq_exclude is not None) and (not gsq or a.profile != "38f"):
    ap.error("--gsq-audit and --gsq-exclude require iq3 38f")
if gsq:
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
    if runtime != "iq2" or profile not in ("1m", "1m-38b", "1m-38b-sparse", "1m-38c"):
        ap.error("--long-cache is only available for IQ2 1m")
    modes = cfg.get("long_cache", {})
    if a.long_cache not in modes:
        ap.error("Unknown long-cache mode. Choose from " + ", ".join(modes))
    settings.update(modes[a.long_cache])
if gsq and not a.gsq_control:
    settings.update(selected["env"])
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
        ap.error("--adaptive-refresh requires IQ2 38c or IQ3 38d/38e/38f")
    if a.adaptive_refresh != "off":
        settings["MUSE_LC_38C_ADAPTIVE_REFRESH"] = "1" if a.adaptive_refresh == "on" else a.adaptive_refresh
    else:
        settings.pop("MUSE_LC_38C_ADAPTIVE_REFRESH", None)
default_server = root.parent / ("build-" + runtime) / "bin/llama-server.exe"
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
        if gsq and not a.gsq_control:
            libraries["ggml-cuda.dll"] += (b"MUSE_LC_38D_FUSED", b"MUSE_LC_38D_PREFIX", b"Muse LC 38d reusing")
            libraries["llama.dll"] += (b"MUSE_LC_38D_PREFIX", b"MUSE_LC_38D_PREFILL")
            libraries["llama-server-impl.dll"] += (b"MUSE_LC_38D_SAMPLED", b"MUSE_LC_38D_GREEDY")
            if a.profile == "38e":
                libraries["llama.dll"] += (b"muse_38e_set_selector", b"MUSE_38E_SELECTOR")
                libraries["llama-server-impl.dll"] += (b"MUSE_38E_TREE", b"MUSE_38E_SUFFIX",
                                                       b"MUSE_38E_BLOCK", b"MUSE_38E_DIAGNOSTICS")
            if a.profile == "38f":
                libraries["ggml-cuda.dll"] += (b"MUSE_38F_GSQ", b"Muse 38f paired FFN 16 active",
                                               b"Muse 38f packed verification active", b"Muse 38f shared IQ3 prefill active",
                                               b"MUSE_38F_AUDIT", b"MUSE_38F_EXCLUDE", b"dense-mma", b"few-mma",
                                               b"iq1m-dp4a", b"iq1m-mma", b"iq1m-cublas", b"packed-q4",
                                               b"prefill-iq1m", b"prefill-iq", b"prefill-mma", b"prefill-q4",
                                               b"mixed-pair", b"prefill-pair", b"Muse 38f mixed FFN fusion active")
    for filename, required in libraries.items():
        if a.long_cache == "recall" and filename in ("ggml-cuda.dll", "llama.dll"):
            required += (b"muse_lc_terms_v1",)
            if filename == "llama.dll":
                required += (b"MUSE_LC_TERMS",)
        lib = exe.parent / filename
        if not lib.is_file() or not lib.stat().st_size:
            ap.error(f"Missing {lib}. Rebuild the IQ2 patch with shared CUDA libraries")
        with lib.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as binary:
            if any(binary.find(name) == -1 for name in required):
                ap.error(f"{lib} lacks required features for {a.profile}. Rebuild the IQ2 patch")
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
if gsq and not a.gsq_control:
    cmd[cmd.index("-ub") + 1] = str(selected["ubatch"])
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
        if gsq:
            label = "38d control" if a.gsq_control else a.profile
        print(f"Long-cache mode {label} on {a.family.upper()} 1m", flush=True)
if a.devices:
    env["CUDA_VISIBLE_DEVICES"] = a.devices
if a.dry_run:
    print(json.dumps(dict(command=cmd, settings=settings, devices=env.get("CUDA_VISIBLE_DEVICES"))))
else:
    raise SystemExit(subprocess.run(cmd, cwd=exe.parent, env=env).returncode)
