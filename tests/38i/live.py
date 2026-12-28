"""Fail closed if any of the four CUDA/inference paths was not observed."""
import argparse
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks/iq3-38i"))
from suite import PREFIX, load, require  # noqa: E402


def audit(root, control=None):
    plan = load(root / "plan.json")
    require(plan["validate"] and plan["only"] is None, "Use a validation run with all features")
    folder = root / "run1" / "38i"
    log = (folder / "server.log").read_text(encoding="utf8", errors="replace")
    require(not re.search(r"GGML_ASSERT|CUDA error:|compact prefill is using dense fallback|"
                          r"38i historical page cache could not allocate", log), "Failed CUDA check or fallback")
    masks = [int(x) for x in re.findall(r"Muse 38i validated 256 compact causal mask rows at width (\d+)", log)]
    require(any(262144 < n <= 524288 for n in masks) and any(524288 < n <= 1048576 for n in masks),
            "Missing compact mask checks for 512K or 1M")
    reuse = [(int(a), int(b), int(n)) for a, b, n in
             re.findall(r"Muse 38i selector reused (\d+)/(\d+) layer calls at (\d+) pages", log)]
    require("Muse 38i sparse selector validated full sweep" in log and
            "Muse 38i sparse selector validated reuse" in log, "No verified selector reuse")
    hits = [(int(a), int(b)) for a, b in
            re.findall(r"Muse 38i historical GPU page cache validation found (\d+) hits in (\d+)", log)]
    require(hits and all(0 < x <= y for x, y in hits) and "Muse LC validated " in log, "No checked GPU hits")
    require("Muse 38i verified DFlash question mask" in log, "No draft mask check")
    policy = re.findall(r"Muse 38i DFlash question alignment: native (\d+)/(\d+), biased (\d+)/(\d+)", log)
    require(any(int(a[1]) > 0 and int(a[3]) > 0 for a in policy), "No accepted-token feedback")
    tasks = {}
    for label, n in PREFIX.items():
        if not n:
            continue
        tasks[label] = {}
        for task in ("prefill", "lru"):
            item = load(folder / label / (task + ".json"))
            t, stats = item["timings"], item["restore"]
            require(stats["n_restored"] == t["cache_n"] == n and stats["n_read"] > 0, "Refill or wrong prefix")
            require(t["prompt_n"] == (4096 if task == "prefill" else len(item["suffix"])), "Wrong question")
            require(task != "lru" or t.get("draft_n", 0) > 0, "No speculation")
            tasks[label][task] = t["predicted_n"]
            if control and task == "lru":
                base = load(control / "run1" / "38f-fastpp" / label / "lru.json")
                require(base["suffix"] == item["suffix"], "Unmatched inputs")
                a, b = base["tokens"], item["tokens"]
                cap = min(len(a), len(b))
                first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), cap)
                tasks[label]["prefix_agreement"] = [first, cap]
    return dict(compact_mask_widths=masks, selector_calls=reuse, page_hits=hits,
                draft_feedback_samples=len(policy), inputs=tasks)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("--control", type=Path, help="Report any changed LRU tokens against the reference")
    args = p.parse_args()
    print(json.dumps(audit(args.results, args.control), indent=2))
