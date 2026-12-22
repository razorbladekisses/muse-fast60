"""Collect paired adaptive 38c runs or verify an exported report without a GPU."""

import argparse
import csv
import datetime
import io
import json
import re
import statistics
from pathlib import Path

DATA = Path(__file__).with_name("results")
SNAPSHOT = "inventory-1701-262016.bin"
SHA256 = "532a8276b850e57bf67ee7ec6372bf4a809dfb40e1433f76f73b3024ab6278e7"
ORIGINAL = [
    "credentials_reverse",
    "three_depots",
    "indirect_depot",
    "two_part_counts",
    "credential_and_count",
    "sum_two_counts",
]
SUITES = {
    "challenge": [
        f"reason-challenge_{kind}_{i + 1:02}"
        for kind, n in (("reverse", 4), ("parts", 6), ("mixed", 6))
        for i in range(n)
    ],
    "transfer": [
        f"reason-new_{kind}_{i + 1:02}"
        for kind, n in (("choice", 12), ("pair", 4), ("stock", 4))
        for i in range(n)
    ],
    "reason": ["reason-" + name for name in ORIGINAL],
    "heldout": ORIGINAL,
    "historical": ["named", "stations0", "stations1"],
    "extended": ["long_list1", "long_list2"],
    "speed": ["prose", "python"],
}
GROUPS = {
    "challenge": SUITES["challenge"],
    "reverse": SUITES["challenge"][:4],
    "parts": SUITES["challenge"][4:10],
    "mixed": SUITES["challenge"][10:],
    "original": SUITES["reason"][:-1],
    "sum": SUITES["reason"][-1:],
    "new": SUITES["transfer"],
    "choice": SUITES["transfer"][:12],
    "pair": SUITES["transfer"][12:16],
    "stock": SUITES["transfer"][16:],
    "named": ["named"],
    "numbered": ["stations0", "stations1"],
    "extended": SUITES["extended"],
    "direct": ORIGINAL[:-1],
    "direct_sum": ORIGINAL[-1:],
}
MODES = {"off": None, "on": "1", "pages": "pages", "checks": "checks", "early": "early"}
QUALITY = ["transfer", "reason", "historical", "extended", "heldout"]
RUNS = {
    "live": ("on", ["transfer", "reason"], 0, False),
    **{f"challenge-{m}": (m, ["challenge"], 0, True) for m in ("off", "on", "pages", "early")},
    "pages": ("pages", ["reason"], 0, True),
    "checks": ("checks", ["reason"], 0, True),
    "period64": ("off", ["reason", "speed"], 512, True),
    "new-period64": ("off", ["transfer"], 0, True),
    "new-pages": ("pages", ["transfer"], 0, True),
    "new-checks": ("checks", ["transfer"], 0, True),
    **{f"quality-{m}": (m, QUALITY, 0, True) for m in ("off", "on")},
    **{f"full-{m}": (m, ["speed"], 0, True) for m in ("off", "on")},
    **{f"fixed-{m}-{i}": (m, ["speed"], 512, False) for m in ("off", "on") for i in (1, 2, 3)},
}


def require(condition, problem):
    if not condition:
        raise ValueError(problem)


def parse(log, *, widths=None):
    # The phase log is emitted before the optional one-batch override.
    # Only the later "targeted" record confirms a successful additional read.
    events = {}
    for line in log.splitlines():
        if "Dense " not in line or "request=" not in line:
            continue
        fields = {k: int(v) for k, v in re.findall(r"(\w+)=(-?\d+)", line)}
        i = fields["request"]
        if "Dense attention phase request=" in line:
            phase = events.setdefault(i, dict(observed=[], periodic=[], targets=[], anchors=[], sparse={}))
            if fields["remaining"] < 0:
                if fields["refresh"]:
                    phase["periodic"].append(fields["generated"])
                elif fields["rows"]:
                    phase["sparse"][fields["generated"]] = fields["batch"]
        elif "Dense attention observed request=" in line:
            # The mixed-document cross-check provides an ordered list of
            # padded attention widths. The primary runs all use exactly 262K.
            require(i in events and i == next(reversed(events)), "Missing or interleaved question")
            require(widths is None or len(events) <= len(widths), "Unexpected extra request")
            expected = 262144 if widths is None else widths[len(events) - 1]
            require(fields["width"] == expected, "Unexpected active history")
            events[i]["observed"].append(re.search(r"layer=(\S+)", line)[1])
        elif "Dense refresh index request=" in line:
            events[i].update(rules=fields["rules"], index_us=fields["elapsed_us"])
        elif "Dense anchored pages request=" in line:
            events[i]["anchors"].append((re.search(r"layer=(\S+)", line)[1], fields["count"]))
        elif "Dense targeted refresh request=" in line:
            events[i]["targets"].append([fields[k] for k in ("generated", "batch", "match", "ahead")])
    require(widths is None or len(widths) == len(events), "Wrong number of requests")
    for row in events.values():
        originals = row.pop("sparse")
        obs = row.pop("observed")
        anchors = row.pop("anchors")
        require(len(set(obs)) == len(obs) == 13, "Missing question evidence")
        require(
            not anchors
            or (
                len(anchors) == 13
                and {k for k, _ in anchors} == set(obs)
                and len({count for _, count in anchors}) == 1
            ),
            "Incomplete page priority",
        )
        for g, b, _, _ in row["targets"]:
            require(originals.pop(g, None) == b, "Override was not sparse")
        row.update(
            observed_layers=len(obs),
            anchored_layers=len(anchors),
            pages=anchors[0][1] if anchors else 0,
            sparse_steps=len(originals),
        )
    return list(events.values())


def extract(folder):
    cfg = json.loads((folder / "settings.json").read_bytes())
    names = [key for suite in cfg["suites"] for key in SUITES[suite]]
    requests = {key: json.loads((folder / (key + ".json")).read_bytes()) for key in names}
    if cfg["env"].get("MUSE_LC_38C_TRACE") == "1":
        trace = parse((folder / "server.log").read_text(encoding="utf8", errors="replace"))
        require(len(trace) == len(names), f"{folder.name} trace length {len(trace)} vs {len(names)}")
        for key, event in zip(names, trace):
            requests[key]["attention"] = event
    return dict(settings=cfg, requests=requests)


def validate(runs):
    require(set(runs) == set(RUNS), "Missing or additional runs")
    reference = runs["quality-off"]["settings"]
    meta = reference["snapshots"][SNAPSHOT]
    require(
        meta["prefix_tokens"] == 262016 and meta["sha256"] == SHA256 and meta["bytes"] == 1182563088,
        "Unexpected inventory prefix",
    )
    require(reference["nmax"] == "15" and reference["profile"] == "38c", "Not 38c")
    require(
        meta["layout"]["context"] == 1048576 and meta["layout"]["question_tail"] == 128,
        "Wrong attention or context window",
    )
    require(
        reference["env"].get("MUSE_LC_38C") == "1" and "MUSE_LC_38C_ADAPTIVE_REFRESH" not in reference["env"],
        "Invalid baseline",
    )
    prompts = {}
    for label, (mode, suites, limit, trace) in RUNS.items():
        env = reference["env"].copy()
        if not trace:
            env.pop("MUSE_LC_38C_TRACE")
        if mode != "off":
            env["MUSE_LC_38C_ADAPTIVE_REFRESH"] = MODES[mode]
        if label in ("period64", "new-period64"):
            env["MUSE_LC_38C_REFRESH"] = "64"
        require(
            runs[label]["settings"] == dict(reference, env=env, suites=suites, limit=limit),
            f"{label} different runtime, cache or settings",
        )
        requests = runs[label]["requests"]
        require(set(requests) == {k for suite in suites for k in SUITES[suite]}, label + " task set")
        for key, q in requests.items():
            name = label + "/" + key
            t, restore = q["timings"], q["restore"]
            require(
                restore["filename"] == SNAPSHOT
                and restore["n_restored"] == t["cache_n"] == 262016
                and t["prompt_n"] == 128
                and q["tokens"] == 262144
                and restore["n_read"] == meta["bytes"],
                name + " prefix",
            )
            params = [q.get(f) for f in ("prompt_hash", "positions", "expected")]
            if key not in SUITES["speed"]:
                params.append(q["limit"])
            require(prompts.setdefault(key, params) == params, name + " mismatched input")
            n = t["predicted_n"]
            require(
                1 < n <= q["limit"] and round((n - 1) * 1000 / t["predicted_ms"], 4) == q["rate"],
                name + " decode",
            )
            if key in SUITES["speed"]:
                require(q["no_reasoning"], name + " channel")
                require((not limit and q["stop"] == "eos") or (limit and n == limit), name + " length")
            else:
                if key in SUITES["historical"]:
                    require(q["matches"] == sum(x in q["found"] for x in q["expected"]), name + " codes")
                else:
                    require(
                        len(q["line_hits"]) == len(q["expected"]) and sum(q["line_hits"]) == q["matches"],
                        name + " lines",
                    )
                require(not q["exact"] or q["matches"] == len(q["expected"]), name + " answer")
                if key.startswith("reason-"):
                    require(q["limit"] == 2048, name + " output budget")
            if trace:
                e = q["attention"]
                targets = e["targets"]
                require(
                    e["observed_layers"] == 13
                    and 0 <= e["pages"] <= 12
                    and e["anchored_layers"] == (13 if e["pages"] else 0),
                    name + " layers",
                )
                require(not targets or mode in ("on", "checks", "early"), name + " unexpected full check")
                require(not e["pages"] or mode in ("on", "pages", "early"), name + " unexpected priority")
                require(("index_us" in e) == (mode != "off"), name + " index")
                for i, (g, b, match, ahead) in enumerate(targets):
                    require(not ahead or mode == "early", name + " uncommitted value prefix")
                    require(
                        8 < g <= n and 3 <= match and 0 <= ahead < min(3, b) and g not in e["periodic"],
                        name + " trigger",
                    )
                    require(i < 1 or g - targets[i - 1][0] >= 24, name + " cooldown")
                    require(i < 2 or g - targets[i - 2][0] >= 128, name + " budget")


def metrics(items):
    ms = sum(q["timings"]["predicted_ms"] for q in items)
    tokens = sum(q["timings"]["predicted_n"] for q in items)
    timing = dict(
        hits=sum(q["matches"] for q in items),
        fields=sum(len(q["expected"]) for q in items),
        exact=sum(q["exact"] for q in items),
        questions=len(items),
        no_final=sum(not q["final"] for q in items),
        tokens=tokens,
        seconds=round(ms / 1000, 3),
        median_ms=round(statistics.median(q["timings"]["predicted_ms"] for q in items), 3),
        restore_prompt_decode_s=round(
            (ms + sum(q["restore"]["wall_ms"] + q["timings"]["prompt_ms"] for q in items)) / 1000, 3
        ),
        decode=round((tokens - len(items)) * 1000 / ms, 3),
    )
    if not all("attention" in q for q in items):
        return timing
    return dict(
        **timing,
        periodic=sum(len(q["attention"]["periodic"]) for q in items),
        additional=sum(len(q["attention"]["targets"]) for q in items),
        checked_questions=sum(bool(q["attention"]["targets"]) for q in items),
        priority=sum(q["attention"]["pages"] > 0 for q in items),
    )


def summary(runs):
    validate(runs)
    summary = {"retrieval": {}, "speed": {}}
    for label, data in runs.items():
        req = data["requests"]
        groups = {g: metrics([req[k] for k in keys]) for g, keys in GROUPS.items() if set(keys) <= set(req)}
        if groups:
            summary["retrieval"][label] = groups
    # Count each reasoning lookup once. The sum, direct-answer variants and
    # repeat trials are separate. The 16 two-part questions are the holdout.
    lookup_keys = GROUPS["original"] + GROUPS["new"] + GROUPS["challenge"]
    summary["lookups"] = {}
    for mode, labels in {
        "off": ("quality-off", "challenge-off"),
        "pages": ("pages", "new-pages", "challenge-pages"),
        "on": ("quality-on", "challenge-on"),
    }.items():
        rows = {k: q for label in labels for k, q in runs[label]["requests"].items()}
        lookups = [rows[k] for k in lookup_keys]
        require(len({q["prompt_hash"] for q in lookups}) == 41, "Duplicate lookup prompts")
        summary["lookups"][mode] = metrics(lookups)
    for key in SUITES["speed"]:
        row = summary["speed"][key] = {}
        for m in ("off", "on"):
            full = runs["full-" + m]["requests"][key]
            fixed = [runs[f"fixed-{m}-{i}"]["requests"][key] for i in (1, 2, 3)]
            rates = [r["rate"] for r in fixed]
            row[m] = dict(
                full=full["rate"],
                tokens=full["timings"]["predicted_n"],
                seconds=round(full["timings"]["predicted_ms"] / 1000, 3),
                fixed=rates,
                median=statistics.median(rates),
            )
        row["same_full_tokens"] = (
            runs["full-on"]["requests"][key]["output_hash"] == runs["full-off"]["requests"][key]["output_hash"]
        )
        row["unique_fixed_outputs"] = len(
            {runs[f"fixed-{m}-{i}"]["requests"][key]["output_hash"] for i in (1, 2, 3) for m in ("off", "on")}
        )
    indices = [q["attention"]["index_us"] for q in runs["quality-on"]["requests"].values()]
    summary["index_us"] = dict(median=statistics.median(indices), max=max(indices))
    before = runs["quality-off"]["requests"]
    after = runs["quality-on"]["requests"]
    live = runs["live"]["requests"]
    summary["untraced"] = dict(
        questions=len(live),
        identical_outputs=sum(q["output_hash"] == after[k]["output_hash"] for k, q in live.items()),
        identical_scores=sum(q["line_hits"] == after[k]["line_hits"] for k, q in live.items()),
    )
    off = {**before, **runs["challenge-off"]["requests"]}
    on = {**after, **runs["challenge-on"]["requests"]}
    changes = {}
    for group, names in GROUPS.items():
        if not all("line_hits" in off[k] for k in names):
            continue
        fields = [(a, b) for k in names for a, b in zip(off[k]["line_hits"], on[k]["line_hits"])]
        changes[group] = {
            "gained": sum(not a and b for a, b in fields),
            "lost": sum(a and not b for a, b in fields),
            "quicker_decode": sum(
                on[k]["timings"]["predicted_ms"] < off[k]["timings"]["predicted_ms"] for k in names
            ),
        }
    summary["paired_fields"] = changes
    summary["restore_median_ms"] = statistics.median(
        q["restore"]["wall_ms"] for cases in (before, after) for q in cases.values()
    )
    summary["prompt_median_ms"] = statistics.median(
        q["timings"]["prompt_ms"] for cases in (before, after) for q in cases.values()
    )
    summary["startup_ms"] = {
        mode: {
            "restore_median": statistics.median(q["restore"]["wall_ms"] for q in cases.values()),
            "prompt_median": statistics.median(q["timings"]["prompt_ms"] for q in cases.values()),
        }
        for mode, cases in (("off", before), ("on", after))
    }
    control = runs["period64"]["requests"]
    for key in SUITES["speed"]:
        row = summary["speed"][key]
        row["period64"] = control[key]["rate"]
        row["same_period64_output"] = (
            control[key]["output_hash"] == runs["fixed-off-1"]["requests"][key]["output_hash"]
        )
    return summary


def validate_sessions(events):
    """A successful single-server trial must close before another is started."""
    closed = set()
    active = None
    previous = None
    for e in events:
        t = datetime.datetime.fromisoformat(e["utc"])
        require(t.tzinfo and (previous is None or t >= previous), "Out of order sessions")
        previous = t
        name = e["run"]
        require(name in RUNS and name not in closed, "Unexpected trial")
        if e["event"] == "start":
            require(active is None, "Overlapping trials")
            active = name
        else:
            require(e["event"] == "end" and active == name, "Mismatched end of trial")
            active = None
            closed.add(name)
    require(active is None and closed == set(RUNS), "Incomplete sessions")


def paired_csv(runs):
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        [
            "task",
            "fields",
            "off_hits",
            "on_hits",
            "off_exact",
            "on_exact",
            "off_tokens",
            "on_tokens",
            "off_tok_s",
            "on_tok_s",
            "priority_pages",
            "periodic_off",
            "periodic_on",
            "extra_full",
            "index_us",
            "pages_only_hits",
            "checks_only_hits",
            "period64_hits",
            "early_hits",
            "untraced_hits",
        ]
    )
    off = {**runs["quality-off"]["requests"], **runs["challenge-off"]["requests"]}
    on = {**runs["quality-on"]["requests"], **runs["challenge-on"]["requests"]}
    for k, r in off.items():
        q = on[k]
        e = q["attention"]

        def hits(*labels):
            for label in labels:
                if k in runs[label]["requests"]:
                    return runs[label]["requests"][k]["matches"]
            return ""

        w.writerow(
            [
                k,
                len(r["expected"]),
                r["matches"],
                q["matches"],
                r["exact"],
                q["exact"],
                r["timings"]["predicted_n"],
                q["timings"]["predicted_n"],
                r["rate"],
                q["rate"],
                e["pages"],
                len(r["attention"]["periodic"]),
                len(e["periodic"]),
                len(e["targets"]),
                e["index_us"],
                hits("pages", "new-pages", "challenge-pages"),
                hits("checks", "new-checks"),
                hits("period64", "new-period64"),
                hits("challenge-early"),
                hits("live"),
            ]
        )
    return f.getvalue()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--collect", type=Path, help="Parent of the run directories")
    ap.add_argument("--data", type=Path, default=DATA)
    a = ap.parse_args()
    path = a.data / "runs.json"
    if a.collect:
        runs = {name: extract(a.collect / name) for name in RUNS}
        sessions = [
            json.loads(line) for line in (a.collect / "sessions.jsonl").read_text(encoding="utf8").splitlines()
        ]
    else:
        runs = json.loads(path.read_bytes())
        sessions = json.loads((a.data / "sessions.json").read_bytes())
    validate_sessions(sessions)
    out = summary(runs)
    table = paired_csv(runs)
    if a.collect:
        a.data.mkdir(exist_ok=False, parents=True)
        path.write_text(json.dumps(runs, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n")
        (a.data / "sessions.json").write_text(
            json.dumps(sessions, indent=2) + "\n", encoding="utf8", newline="\n"
        )
        (a.data / "summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf8", newline="\n")
        (a.data / "paired.csv").write_text(table, encoding="utf8", newline="\n")
    else:
        require(out == json.loads((a.data / "summary.json").read_bytes()), "Stale summary")
        require(table == (a.data / "paired.csv").read_text(encoding="utf8"), "Stale CSV")
    print(
        f"Checked {sum(len(r['requests']) for r in runs.values())} requests on {len(runs)} sequential servers."
    )


if __name__ == "__main__":
    main()
