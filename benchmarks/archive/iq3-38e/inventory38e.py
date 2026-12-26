"""Replay the same 262K questions as 38d. Check both model hashes before restoring."""
import csv
from hashlib import sha256
import json
from pathlib import Path


# Independent cold fills with the two published drafts produced identical bytes.
# Pin the full source and reader manifests, including weights, layout, executable
# hashes and the freshly computed state digest. These are specific to this fixture.
STATE_DIGEST = "2d8789cff462dbfc5f7d6855659efc5b5eeff95b726c454a360ba9866920ecbe"
MANIFESTS = {
    "419bf30f28bf7eba2ee0f44314dc7b2813eaaa8e5d86667942608db85aec9a2c",  # original 38d
    "8d0afb60012268f7d12de540bf512cc85aaf3911b45d73ef7441acbd0f1c05cd",  # rebuilt 38d
    "0256ee9ab3bdb220d4d102727b6d56ed8bec4da69855b8872479952607b9f73c",  # 38e
}
SETTINGS = {
    "38d": "cb36c0b4289e87206a477bb4e80f6a0b215ac874d61b81dfd75b5a30843f7537",
    "38e": "88c679f91980a0acc7d83d35f47ff0e7b125dba1693490108f5b67263132420d",
}


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf8")).hexdigest()


def bind_snapshot(source, current, settings):
    if source == current:
        return source
    if (digest(source) not in MANIFESTS or digest(current) not in MANIFESTS or
            source["sha256"] != STATE_DIGEST or current["sha256"] != STATE_DIGEST or
            digest(settings) != SETTINGS.get(current["creator"])):
        raise ValueError("Snapshot build, layout or weights differ. Use a compatible cache directory.")
    # Preserve the original sidecar, including the actual creator, on disk and
    # in the report. The active reader can use a different build or draft.
    return dict(source, reader=dict(profile=current["creator"], libraries=current["libraries"],
                                   draft_sha256=current["draft_sha256"]))


def reader_draft(snap, run):
    if "reader" in snap:
        reader = snap["reader"]
        assert snap["sha256"] == STATE_DIGEST and reader["profile"] == run["profile"]
        assert reader["libraries"] == run["binaries"]
        return reader["draft_sha256"]
    assert snap["creator"] == run["profile"] and snap["libraries"] == run["binaries"]
    return snap["draft_sha256"]


def run(req, record, cache, out, summary, *, sample_seed=None, recheck=None):
    # bench.py loads the 38d fixtures first.
    from compare import paired, questions, manifest

    root = Path(__file__).resolve().parents[3]
    profile = summary["profile"]
    selected = json.loads((root / "src/iq3/profiles.json").read_bytes())["presets"][profile]
    compact = json.loads((root / "src/iq2/profiles.json").read_bytes())
    spec = selected if selected.get("fast_draft") == summary["draft"] else compact
    assert spec["fast_draft"] == summary["draft"] and summary["target"] == selected["target"]
    path = cache / paired.INV
    meta = path.with_suffix(".bin.json")

    def identity():
        data = manifest(path, profile, summary["binaries"])
        data.update(target_sha256=selected["target_sha256"], draft_sha256=spec["fast_draft_sha256"])
        data["layout"].update(ubatch=selected["ubatch"], prefix_rows=int(summary["settings"]["MUSE_GPU_PREFIX"]))
        if profile == "38e":
            data["settings"] = summary["settings"]
        return data

    if path.exists() or meta.exists():
        if not (path.is_file() and meta.is_file()):
            raise ValueError("Incomplete saved state. Both the snapshot and its manifest are required.")
        snapshot = bind_snapshot(json.loads(meta.read_bytes()), identity(), summary["settings"])
        if "reader" in snapshot:
            print("Reusing verified inventory state from", snapshot["creator"], "for", profile, flush=True)
    else:
        if sample_seed is not None or recheck:
            raise ValueError("Run inventory first to save this profile's real prefix")
        paired.run(req, "fill", record, None, cache)
        snapshot = identity()
        with meta.open("x", encoding="utf8") as f:
            json.dump(snapshot, f, indent=2)
    record("snapshot", snapshot)

    if recheck:
        # Repeat only questions with a scoring disagreement. Never count
        # a repeat as a new question or use it to replace the primary result.
        with recheck.open(encoding="utf8", newline="") as stream:
            rows = [r for r in csv.DictReader(stream) if r["group"] in ("reason-5", "reason-20", "reason-16")]
        by_profile = [{r["task"]: r for r in rows if r["profile"] == name} for name in ("38d", "38e")]
        a, b = by_profile
        assert len(a) == len(b) == 41 and a.keys() == b.keys()
        p, _, _ = paired.fixtures(req)
        cases = list(paired.heldout.build_cases(req, p[:-128], p, True))
        cases.extend(questions.build(req, p, False))
        cases.extend(questions.build(req, p, True))
        for case in cases:
            key = case.name
            if key not in a or all(a[key][k] == b[key][k] for k in ("hits", "exact")):
                continue
            assert a[key]["prompt_sha256"] == b[key]["prompt_sha256"] == paired.hash_of(case.prompt)
            assert case.prompt[:-128] == p[:-128] and case.n_predict == int(b[key]["limit"])
            restore = paired.disk(req, "restore", paired.INV)
            assert restore["n_restored"] == 262016
            ans = paired.ask(req, case.prompt, case.n_predict, 262016)
            record(key, dict(**paired.describe(case.prompt, ans), **paired.heldout.score(case, ans["content"])))
        return

    if sample_seed is not None:
        from turn import visible
        opened = summary.get("open_turn", False)
        # Both formats share the saved prefix. Only the forced final recipient
        # and an equal number of filler tokens before the question differ.
        p, codes, _ = paired.fixtures(req)
        for task, ids, limit in paired.speed_prompts(req, p, codes, open_turn=opened):
            restore = paired.disk(req, "restore", paired.INV)
            assert restore["n_restored"] == 262016 and len(ids) == 262144
            answer = req("completion", dict(
                id_slot=0, prompt=ids, n_predict=limit, seed=sample_seed,
                temperature=1., top_k=64, top_p=.95, min_p=0., stream=False,
                cache_prompt=True, return_tokens=True))
            t = answer["timings"]
            assert t["cache_n"] == 262016 and t["prompt_n"] == 128
            assert not answer.get("truncated") and 1 < t["predicted_n"] <= limit
            text, response_format = visible(answer["content"], opened)
            (out / (task + ".txt")).write_bytes(text.encode("utf8"))
            record(task, dict(**paired.describe(ids, answer), restore=restore, seed=sample_seed,
                              visible_hash=paired.followup.digest(text), limit=limit,
                              response_format=response_format))
        return

    def save_text(name, text):
        if "to=self<|message|>" not in text:
            (out / (name + ".txt")).write_text(text, encoding="utf8")

    for suite in ("historical", "python", "reason", "heldout", "extended"):
        paired.run(req, suite, record, None, cache, save_text=save_text if suite == "python" else None)
    questions.run(req, record)
    questions.run(req, record, challenge=True)

    # Use a longer allowance for the three named codes, scored separately.
    p, codes, pos = paired.fixtures(req)
    restore = paired.disk(req, "restore", paired.INV)
    assert restore["n_restored"] == 262016
    answer = paired.ask(req, p, 2048, 262016)
    record("named-2048", dict(**paired.describe(p, answer), restore=restore,
                              limit=2048, expected=codes, positions=pos,
                              **paired.budgets.verdict(answer["content"], codes)))
