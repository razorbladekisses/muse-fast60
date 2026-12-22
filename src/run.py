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
ap.add_argument("profile", help="IQ2: 38c, 38b, 38b-sparse, 38a (1m), standard. IQ3: standard.")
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
                help="38c only. Prioritize unique source pages and check full history at ambiguous copies. "
                     "Use pages or checks to isolate one component.")
ap.add_argument("--long-cache", metavar="MODE", help="IQ2 1m only. Choose q4, recent, async, hybrid, sparse, 38b, 38b-sparse, 38c, fast, full, dense, recall, question")
a = ap.parse_args()
cfg = json.loads((root / a.family / "profiles.json").read_text(encoding="utf8"))
if a.family == "iq2":
    if a.profile == "38a":
        a.profile = "1m"
    elif a.profile in ("38b", "38b-sparse", "38c"):
        a.profile = "1m-" + a.profile
if a.profile not in cfg["presets"]:
    ap.error("Choose from " + ", ".join(cfg["presets"]))
p = cfg["presets"][a.profile]
if "base" in p:
    if a.long_cache:
        ap.error("This profile already selects its cache mode. Use 1m for custom modes.")
    a.long_cache = p["long_cache"]
    p = cfg["presets"][p["base"]]
if a.long_cache:
    a.long_cache = {"all": "38b-sparse", "38b": "question"}.get(a.long_cache, a.long_cache)
settings = dict(p["env"])
if a.long_cache:
    if a.family != "iq2" or a.profile not in ("1m", "1m-38b", "1m-38b-sparse", "1m-38c"):
        ap.error("--long-cache is only available for IQ2 1m")
    modes = cfg.get("long_cache", {})
    if a.long_cache not in modes:
        ap.error("Unknown long-cache mode. Choose from " + ", ".join(modes))
    settings.update(modes[a.long_cache])
if a.adaptive_refresh is not None:
    if a.long_cache != "38c":
        ap.error("--adaptive-refresh requires IQ2 38c")
    if a.adaptive_refresh != "off":
        settings["MUSE_LC_38C_ADAPTIVE_REFRESH"] = "1" if a.adaptive_refresh == "on" else a.adaptive_refresh
    else:
        settings.pop("MUSE_LC_38C_ADAPTIVE_REFRESH", None)
default_server = root.parent / ("build-" + a.family) / "bin/llama-server.exe"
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
                ap.error(f"{lib} lacks the long-cache changes. Rebuild the IQ2 patch")
            if binary.find(b"MUSE_TEST_PAD_ROWS") != -1:
                ap.error("Use the production DLL. The separate simulation DLL is for measure.py only")


def model(role):
    path = a.models.resolve() / cfg[role]
    alt = path.parent / "Experimental" / path.name
    if not path.exists() and alt.exists():
        path = alt
    if a.verify or not a.dry_run:
        if not path.is_file() or path.stat().st_size != cfg[role + "_size"]:
            ap.error(f"Missing or wrong size {path}")
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != cfg[role + "_sha256"]:
                ap.error(f"Wrong SHA256 {path}")
    return str(path)


draft = "fast_draft" if a.profile in cfg.get("compact_profiles", []) else "draft"
cmd = [str(exe), "-m", model("target"), "-md", model(draft),
       "--host", "127.0.0.1", "--port", str(a.port), "--alias", "muse-glimmer-1.5-30b",
       "--api-key-file", str(a.key_file.resolve()) if a.key_file else "<key-file>",
       "--offline", "--no-webui", "--no-agent", "--no-mmproj", "--no-slots", "--jinja",
       "--reasoning-effort", "low", "--reasoning-budget", str(cfg["reasoning_budget"]),
       "-np", "1", "-fa", "on", "--cache-ram", "0", "--cache-prompt",
       "--no-cache-idle-slots", "-fit", "off", "-lv", "2", *p["args"]]
if a.long_cache == "38c":
    cmd[cmd.index("--spec-draft-n-max") + 1] = str(cfg["presets"]["1m-38c"]["draft_max"])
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
        print(f"Long-cache mode {label} on IQ2 1m", flush=True)
if a.devices:
    env["CUDA_VISIBLE_DEVICES"] = a.devices
if a.dry_run:
    print(json.dumps(dict(command=cmd, settings=settings, devices=env.get("CUDA_VISIBLE_DEVICES"))))
else:
    raise SystemExit(subprocess.run(cmd, cwd=exe.parent, env=env).returncode)
