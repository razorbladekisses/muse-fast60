"""38k-next single-GPU replay of the real 38i and 38j benchmark prompts."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "iq3-38i"))
import bench as b
from suite import CAP, PREFIX, PYTHON, TASKS, WIDTH, Fixture, load, require

PROFILE = "38k-next"
SPECS = load(HERE / "continuations.json")


def config(args, profile, port, secret):
    cfg = json.loads(sp.check_output([
        sys.executable, "-B", b.REPO / "src/38k-next/run.py", "--dry-run", "--verify-runtime",
        "--verify-models", "--models", args.models, "--devices", args.device, "--greedy",
        "--selector", args.selector, "--port", str(port), "--key-file", secret,
        "--slot-save-path", args.cache_root / "kv"], creationflags=b.CREATE))
    cmd, flags = cfg["command"], cfg["settings"]
    require(cfg["devices"] == args.device and cfg["profile"] == profile, "Wrong device/profile")
    for k in ("MUSE_38F_FASTPP", "MUSE_38I_DRAFT", "MUSE_38J", "MUSE_38K", "MUSE_38KN"):
        require(flags.get(k) == "1", "Missing feature " + k)
    for label in PREFIX:
        if not PREFIX[label]:
            continue
        old = load(args.cache_root / "38f" / label / "launch.json")["command"]
        for flag in ("-m", "-md"):
            require(Path(old[old.index(flag)+1]).name == Path(cmd[cmd.index(flag)+1]).name,
                    "Wrong GGUF for saved cache")
    sel = cfg["selector"]
    plan = dict(selector=sel, enabled=cfg["enabled"], settings=flags, models=cfg["model_index"])
    meta = args.out / "configuration.json"
    if meta.exists():
        require(load(meta) == plan, "Settings changed. Use a separate output folder.")
    else:
        b.save(meta, plan)
    b.status("verified", profile, "selector", sel, "features", len(cfg["enabled"]))
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(
        ("MUSE_", "LLAMA_ARG_", "GGML_CUDA_", "LLAMA_KV_", "CUDA_VISIBLE_DEVICES"))}
    env.update(flags)
    env["CUDA_VISIBLE_DEVICES"] = args.device
    cmd.extend(["--timeout", "21600"])
    return cmd, env, flags


def check_inputs(args):
    paths = {}
    for label in PREFIX:
        fx = Fixture(args.cache_root, label)
        if not fx.n:
            continue
        old = load(args.cache_root / "38f" / label / "cache.json")["save"]
        require((fx.n, fx.size) == (old["n_saved"], old["n_written"]), "Cache metadata mismatch")
        paths[label] = dict(filename=fx.snapshot.name, n=fx.n, size=fx.size,
                            modified=fx.snapshot.stat().st_mtime_ns)
    return paths


def read_slots(call, paths, dest):
    checks = {}
    for label, m in paths.items():
        start = time.monotonic()
        r = call("slots/0?action=restore", {"filename": m["filename"]})
        require((r["n_restored"], r["n_read"]) == (m["n"], m["size"]), "Slot incompatible")
        checks[label] = dict(response=r, wall_s=time.monotonic()-start)
        b.status("restore check", label, r["n_restored"], "tokens in", round(checks[label]["wall_s"], 3), "s")
    call("slots/0?action=erase", {})
    b.save(dest, checks)


def run(call, args, phase, label, task):
    fx = Fixture(args.cache_root, label)
    ref = SPECS["prompts"][label].get(task)
    if ref:
        require(ref["cached"] == fx.n and ref["limit"] == min(12288, WIDTH-len(ref["suffix"])-fx.n-32),
                "Prompt or output cap differs from reference")
        fx.inputs = lambda api, name: ref["suffix"]
        CAP[task] = ref["limit"]
    extra = SPECS["alternate"] if phase == "dry" else {}

    def api(endpoint, body=None):
        if endpoint == "completion":
            body.update(extra)
        r = call(endpoint, body)
        if endpoint == "completion":
            g = r["generation_settings"]
            require(g["temperature"] == 0 and g["seed"] == 2345 and
                    all(g[k] == v for k, v in extra.items()), "Sampling settings changed")
        return r

    row = b.run_one(api, fx, task, args)
    t, seq = row["timings"], row["tokens"]
    require(len(seq) == t["predicted_n"], "Incomplete token list")
    repeat = max(Counter(zip(*(seq[i:] for i in range(8)))).values(), default=0)
    row.update(profile=PROFILE, phase=phase, sampling=extra, temperature=0, seed=2345, repeat8=repeat)
    if ref:
        row["question"] = ref["question"]
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "cache-root", "models"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--device", required=True, help="GPU 0 UUID as reported by nvidia-smi")
    p.add_argument("--selector", choices=("auto", "gpu", "cpu"), default="auto")
    p.add_argument("--phases", nargs="+", choices=("pass1", "pass2", "full", "dry"),
                   default=["pass1", "pass2", "full"])
    p.add_argument("--contexts", nargs="+", choices=tuple(PREFIX), default=list(PREFIX))
    p.add_argument("--tasks", nargs="+", choices=(*TASKS, "cpp", "prose"))
    args = p.parse_args()
    args.probe = 0
    args.out = args.out.resolve()
    args.cache_root = args.cache_root.resolve(strict=True)
    args.models = args.models.resolve(strict=True)
    require(not args.out.is_relative_to(args.cache_root), "Keep outputs outside the fixture directory")
    args.out.mkdir(exist_ok=True, parents=True)
    gpu = sp.check_output(["nvidia-smi", "-i", "0", "--query-gpu=uuid", "--format=csv,noheader"],
                          creationflags=b.CREATE).decode().strip()
    require(gpu == args.device, "Sampler and target GPU differ")
    b.config = config
    with b.exclusive(args.out):
        paths = check_inputs(args)
        plan = dict(version=1, device=gpu, selector=args.selector, cache=paths,
                    models=str(args.models), seed=2345, temperature=0, window=WIDTH)
        m = args.out / "plan.json"
        if m.exists():
            require(load(m) == plan, "Conflicting run or changed snapshot")
        else:
            b.save(m, plan)
        for phase in args.phases:
            dest = args.out / phase
            dest.mkdir(exist_ok=True)
            tasks = TASKS if phase.startswith("pass") else ("cpp", "prose")
            jobs = [(label, task) for label in args.contexts for task in tasks
                    if (not args.tasks or task in args.tasks) and not (dest/label/(task+".json")).exists()]
            if not jobs:
                continue
            with b.server(args, PROFILE, dest) as call:
                if not (args.out / "restores.json").exists():
                    read_slots(call, paths, args.out / "restores.json")
                for label, task in jobs:
                    path = dest / label / (task + ".json")
                    path.parent.mkdir(exist_ok=True)
                    row = run(call, args, phase, label, task)
                    b.save(path, row)
                    t = row["timings"]
                    b.status("result", phase, label, task, "cache", t["cache_n"],
                             "pp", round(t["prompt_per_second"], 2), "tg", round(t["predicted_per_second"], 2),
                             "tokens", t["predicted_n"], row["stop_type"], "repeat8", row["repeat8"],
                             "hits", row.get("correct", "-"))
            require(check_inputs(args) == paths, "Snapshot changed")
    b.status("finished", args.out)


if __name__ == "__main__":
    main()
