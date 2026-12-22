"""Check the CUDA trace, follow committed paths and aggregate only measured decisions."""

import argparse
import json
import re
import struct
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from replay import BENCH, CASES, STATIONS, heldout

LAYERS = list(range(3, 52, 4))
HEADS = 32
PREFIX = 262016
WIDTH = 128
FIELDS = ("record", "number", "code", "first_code_token", "page")
CHECKS = 6
ALT = {15805: [16805], 1875: [11785, 175], 7310: [17310], 11700: [16700, 3510], 9325: [], 2080: []}


def load(file):
    return json.loads(file.read_bytes())


def check(test, msg):
    if not test:
        raise ValueError(msg)


def paths(file):
    rows = {}
    for line in file.read_text(encoding="utf8", errors="replace").splitlines():
        if "ATTN_BRANCH " not in line:
            continue
        req, start, width, *idx = map(int, line.split("ATTN_BRANCH ", 1)[1].split())
        check(
            (req, start) not in rows
            and 0 < len(idx) <= width
            and idx[0] == 0
            and len(set(idx)) == len(idx)
            and min(idx) == 0
            and max(idx) < width,
            "Invalid branch",
        )
        rows[req, start] = (width, idx)
    return rows


def frames(file, spans):
    """Group one call to llama_decode across all global layers."""
    hdr = struct.Struct("<11i64s")
    size = len(spans)
    with file.open("rb") as f:
        serial = 0
        while raw := f.read(hdr.size):
            serial += 1
            layers = []
            prior = None
            for layer in LAYERS:
                if layers:
                    raw = f.read(hdr.size)
                mg, req, rem, gen, ba, ser, nq, pages, kept, n, sz, name = hdr.unpack(raw)
                check(
                    mg == 0x514B4131
                    and serial == ser
                    and nq == ba
                    and 0 < nq <= 64
                    and n == size
                    and sz == nq * HEADS * (CHECKS + 2 * len(FIELDS) * size)
                    and 0 < kept <= pages
                    and 1024 <= pages < 1100,
                    f"Unexpected header at {serial}",
                )
                check(name.split(b"\0")[0].decode() == f"cache_k_l{layer}", f"Layer order {name}")
                key = (req, rem, gen, ba, ser, pages)
                if prior is not None:
                    check(key == prior, "Phase changed between layers")
                prior = key
                ids = np.fromfile(f, dtype="<i4", count=kept)
                check(
                    len(ids) == kept and ids[0] >= 0 and ids[-1] < pages and np.all(np.diff(ids) > 0),
                    "Invalid physical page map",
                )
                data = np.fromfile(f, dtype="<f4", count=sz).reshape(nq, HEADS, -1)
                layers.append((ids, data))
            yield key, layers


def normalize(sample):
    return float(f"{float(sample):.8g}")


def align(batches, paths_by_key, info, spans):
    """Row zero of the prompt's last position predicts output zero."""
    n = info["predicted"]
    cols = WIDTH + n - 1
    masses = np.empty((cols, len(LAYERS), HEADS, len(spans), 2, len(FIELDS)), dtype=np.float32)
    # Physical pages, independently of any numerical attention threshold.
    seen = np.zeros((cols, len(LAYERS), len(spans), 2), dtype=bool)
    pages_used = np.zeros((cols, len(LAYERS)), dtype=np.int32)
    dense = pages_used.astype(bool)
    ends = np.array([[s["begin"] // 256, (s["end"] - 1) // 256] for s in spans])
    stats = Counter()
    cursor = 0
    max_raw, max_norm, max_subset = 0.0, 0.0, 0.0
    hist = Counter()
    for i, ((req, rem, g, width, serial, pages), layers) in enumerate(batches):
        if rem >= 0:
            check(g == 0 and WIDTH - rem == cursor and 0 < width <= rem, "Prompt gap")
            path = list(range(width))
        else:
            check(g == cursor - WIDTH + 1 and g > 0, "Generation gap")
            next_g = batches[i + 1][0][2] if i + 1 < len(batches) else n
            delta = next_g - g
            check(0 < delta <= width, "No committed output")
            entry = paths_by_key.pop((req, g), None)
            if entry:
                given, branches = entry
                check(
                    given == width and (len(branches) == delta or next_g == n and len(branches) >= delta),
                    f"Accepted path length {len(branches)} vs {delta} at {g}",
                )
                path = branches[:delta]
                stats["tree_batches"] += 1
                stats["nonlinear_rows"] += sum(j != r for j, r in enumerate(path))
            else:
                path = list(range(delta))
                stats["linear_batches"] += 1
            stats["discarded_rows"] += width - delta
        sel = slice(cursor, cursor + len(path))
        for li, (ids, raw) in enumerate(layers):
            metrics = raw[:, :, :CHECKS]
            check(
                np.all(np.isfinite(raw)) and np.all(metrics[:, :, 5] == 0),
                f"Missing scores at {req}/{serial}/{li}",
            )
            check(np.all((metrics[:, :, 0] >= 1) & (metrics[:, :, 0] <= 256)), "Stream-K partition count")
            max_raw = max(max_raw, float(np.max(metrics[:, :, 4])))
            max_norm = max(max_norm, float(np.max(np.abs(metrics[:, :, 1] - metrics[:, :, 2]))))
            max_subset = max(max_subset, float(np.max(metrics[:, :, 2] - metrics[:, :, 3])))
            check(
                max_raw < 1e-3 and max_norm < 1e-3 and max_subset < 1e-3,
                f"Failed independent validation {max_raw}, {max_norm}, {max_subset}",
            )
            stats["checked_head_rows"] += width * HEADS
            arr = raw[path, :, CHECKS:].reshape(len(path), HEADS, len(spans), 2, len(FIELDS))
            check(
                arr.min() >= 0
                and arr.max() <= 1.0001
                and np.all(arr[..., 2] <= arr[..., 0] + 1e-6)
                and np.all(arr[..., 0] <= arr[..., 4] + 1e-6),
                "Impossible attention mass",
            )
            lookup = np.zeros(pages, dtype=bool)
            lookup[ids] = True
            flag = lookup[ends]
            check(not np.any(arr[:, :, ~flag[:, 1], 0, 2]), "Mass on a missing code page")
            seen[sel, li] = flag
            masses[sel, li] = arr
            pages_used[sel, li] = len(ids)
            dense[sel, li] = len(ids) == pages
            if rem < 0:
                hist["full" if len(ids) == pages else str(len(ids) * 256)] += len(path)
        cursor += len(path)
    check(cursor == cols and dense[:WIDTH].all(), "Incomplete coverage")
    check(
        np.all(dense == dense[:, [0]]) and np.all(pages_used == pages_used[:, [0]]),
        "Mixed budgets within a step",
    )
    check(all(v % len(LAYERS) == 0 for v in hist.values()), "Variable budget by layer")
    stats.update(dict(committed_decode=n - 1, prompt_rows=WIDTH, batches=len(batches)))
    stats = dict(stats)
    stats.update(
        max_raw_error=max_raw,
        max_lse_error=max_norm,
        max_subset_excess=max_subset,
        decode_rows={k: v // len(LAYERS) for k, v in hist.items()},
    )
    return masses, seen, dense, pages_used, stats


def read_trace(directory):
    settings = load(directory / "settings.json")
    profile = settings["profile"]
    archive = load(BENCH / "results" / (profile + ".json"))["requests"]
    order = load(directory / "order.json")
    check(order == list(CASES), "Expected all three requests in fixture order")
    spans = load(directory / "spans.json")
    check([s["station"] for s in spans] == STATIONS, "Unexpected station list")
    check(
        [[int(x) for x in row.split()] for row in (directory / "attention.bin.spans").read_text().splitlines()]
        == [list(s.values()) for s in spans],
        "Span manifest mismatch",
    )
    branches = paths(directory / "server.log")
    log = (directory / "server.log").read_text(encoding="utf8", errors="replace")
    counts = re.findall(r"statistics\s+draft-dflash2:.*?#gen drafts =\s*(\d+)", log)
    check(counts and int(counts[-1]) == len(branches), "Missing DFlash branch paths")
    batches = defaultdict(list)
    for header, layers in frames(directory / "attention.bin", spans):
        batches[header[0]].append((header, layers))
    check(len(batches) == len(order), "Request count")
    for name, group in zip(order, batches.values(), strict=True):
        info = load(directory / (name + ".json"))
        old = archive[name]
        check(
            info["request"] == name
            and info["exact_replay"]
            and info["restored"] == PREFIX
            and info["tokens"] == 262144
            and info["predicted"] == info["returned"] == old["timings"]["predicted_n"]
            and info["draft_n"] == old["timings"]["draft_n"]
            and info["accepted"] == old["timings"]["draft_n_accepted"]
            and all(info[k] == old[k] for k in ("prompt_hash", "output_hash", "response_hash", "stop")),
            "Request changed",
        )
        yield info, align(group, branches, info, spans)
    check(not branches, "Unused branches")


def views(info, field):
    """Question positions are input rows. A generated token uses the preceding query."""

    def predicted(bounds):
        begin, end = bounds
        check(0 <= begin < end <= info["predicted"], "Out-of-range token span")
        return slice(WIDTH - 1 + begin, WIDTH - 1 + end)

    yield "question", slice(*info["question"])
    yield "question_number", slice(*field["question_id"])
    yield "decode", slice(WIDTH, None)
    for name in ("first", "final"):
        s = predicted(field[name])
        yield name + "_start", slice(s.start, s.start + 1)
        if s.stop > s.start + 1:
            yield name + "_next", slice(s.start + 1, s.start + 2)
        yield name + "_code", s


def summarize(profile, info, data, visible, store, evidence):
    masses, seen, dense, _, stats = data
    codes = dict(heldout._station_codes())
    case = info["request"]
    for field, line in zip(info["fields"], visible[profile][case], strict=True):
        n = field["station"]
        (origin,) = [k for k, code in codes.items() if code == line]
        targets = [n] + ALT[n]
        check(origin in targets, "Unexpected emitted station")
        check(
            field["first"][0] <= field["final"][0] and info["final_start"] <= field["final"][0],
            "Final token range error",
        )
        for view, s in views(info, field):
            for k in targets:
                index = STATIONS.index(k)
                x = masses[s, :, :, index, :, :]
                visibility = seen[s, :, index, :]
                # Preserve each head's mean separately. Missing keys contribute zero.
                values = x.mean(axis=0, dtype=np.float64)
                vis = visibility.sum(axis=0, dtype=np.int32)
                sample = len(evidence)
                store["head_mass"].append(values.astype(np.float32))
                store["page_counts"].append(vis)
                store["full_counts"].append(dense[s].sum(axis=0, dtype=np.int32))
                m = values.mean(axis=(0, 1))
                record = dict(
                    row=sample,
                    profile=profile,
                    case=case,
                    target=n,
                    returned_station=origin,
                    view=view,
                    station=k,
                    queries=len(x),
                    layer_queries=len(x) * len(LAYERS),
                    full=int(dense[s].sum()),
                    number_start_visible=int(vis[:, 0].sum()),
                    code_visible=int(vis[:, 1].sum()),
                    both_pages_visible=int(visibility.all(axis=-1).sum()),
                )
                for ix, col in enumerate(FIELDS):
                    record[col + "_pct"] = normalize(m[0, ix] * 100)
                    record["rescore_" + col + "_pct"] = normalize(m[1, ix] * 100)
                record["peak_record_head_pct"] = normalize(values[:, :, 0, 0].max() * 100)
                evidence.append(record)
    return {**info, "validation": stats}


def dense_check(directory, profile):
    config = load(directory / "settings.json")
    check(config["profile"] == profile and load(directory / "order.json") == list(CASES), "Wrong control")
    requests = {name: load(directory / (name + ".json")) for name in CASES}
    reference = load(BENCH / "results" / (profile + ".json"))["requests"]
    for name, info in requests.items():
        check(
            info["prompt_hash"] == reference[name]["prompt_hash"]
            and info["restored"] == PREFIX
            and info["control"] == "full_decode"
            and info["predicted"] <= 2048,
            "Control input mismatch",
        )
    if profile == "38b":
        check(config["env"]["MUSE_ATTN_DENSE"] == "1", "Missing wide-batch override")
        n = 0
        seq = set()
        for (req, rem, gen, width, serial, pages), layers in frames(
            directory / "attention.bin", load(directory / "spans.json")
        ):
            check(all(len(ids) == pages for ids, _ in layers), "Sparse page in full control")
            n += 1
            seq.add(req)
        check(len(seq) == 3 and n > 3 * 16, "Missing dense control traces")
        mode = dict(verified_all_page_batches=n, mode="wide-batch override in diagnostic build")
    else:
        check(config["env"]["MUSE_LC_38C_INITIAL"] == "2048", "Unexpected initial span")
        log = (directory / "server.log").read_text(encoding="utf8", errors="replace")
        check(
            "Muse LC sparse attention" not in log
            and "remaining=-1" not in log
            and "Dense attention phase" in log,
            "Unexpected sparse or refresh phase",
        )
        mode = dict(initial=2048, mode="installed 38c with full initial span")
    return dict(**mode, requests=requests)


def validate_schedule(directory, schedule):
    actual = [
        tuple(map(int, line.split("ATTN_ROUND ")[1].split()[1:]))
        for line in (directory / "server.log").read_text(encoding="utf8", errors="replace").splitlines()
        if "ATTN_ROUND " in line
    ]
    expected = [tuple(map(int, r.split())) for r in schedule.read_text(encoding="ascii").splitlines()]
    check(actual == expected and len(actual) > 0, "Incorrect or incomplete DFlash timing sequence")
    return len(expected)


def refresh_checks(root, reference):
    result = {}
    baseline = None
    case = "reason-indirect_depot"
    for period in (128, 64, 56, 66):
        folder = root / f"refresh{period}"
        spans = load(folder / "spans.json")
        info = load(folder / (case + ".json"))
        check(
            info["refresh"] == period
            and info["prompt_hash"] == reference["prompt_hash"]
            and info["restored"] == PREFIX
            and info["stop"] == "eos",
            "Refresh input differs",
        )
        if baseline is None:
            check(info["output_hash"] == reference["output_hash"], "Refresh baseline diverged")
            baseline = info
        trace = list(frames(folder / "attention.bin", spans))
        mass, _, dense, _, stats = align(trace, paths(folder / "server.log"), info, spans)
        full = [g for (_, rem, g, _, _, pages), layers in trace if rem < 0 and len(layers[0][0]) == pages]
        check(full[:3] == [1, 5, 7], "Different warmup")
        check((full[3:] or [128])[0] == period, "Requested interval did not match its first batch")
        evidence = {}
        for j in (65, 66):
            i = WIDTH - 1 + j
            attention = mass[i].mean(axis=(0, 1), dtype=np.float64)
            evidence[j] = dict(
                full=bool(dense[i, 0]),
                record_pct={k: normalize(attention[STATIONS.index(k), 0, 0] * 100) for k in (11700, 16700)},
            )
        result[period] = dict(
            codes=info["codes"],
            output_hash=info["output_hash"],
            predicted=info["predicted"],
            prefix_matches={k: h == baseline["prefix_sha256"][k] for k, h in info["prefix_sha256"].items()},
            full_batches_after_warmup=full[3:],
            validation=stats,
            decisions=evidence,
        )
    return result


def single_checks(folder, reference):
    data = load(folder / "trials.json")
    check(set(data) == {"15805", "1875", "7310", "11700"}, "Missing one-batch controls")
    for n, trial in data.items():
        before = trial["baseline"]
        after = trial["control"]
        ref = reference[trial["case"]]
        (first,) = [f["first"][0] for f in ref["fields"] if f["station"] == int(n)]
        check(
            first == trial["first_code_index"]
            and before["output_hash"] == ref["output_hash"]
            and before["prompt_hash"] == after["prompt_hash"] == ref["prompt_hash"]
            and before["restored"] == after["restored"] == PREFIX,
            "Incorrect single-batch baseline",
        )
        check(
            trial["prefix_tokens_matching"] >= first and trial["same_prefix_through_decision"],
            "Prefix changed before the first code token",
        )
    return dict(libraries=load(folder / "settings.json")["hashes"], trials=data)


def export(args):
    import csv
    import hashlib

    check(not args.out.exists(), "Use a new output directory")
    visible = load(BENCH / "results/visible-lines.json")
    summary = {
        "context_allocation": 1048576,
        "restored_tokens": PREFIX,
        "global_layers": LAYERS,
        "heads_per_layer": HEADS,
        "stations": load(args.b / "spans.json"),
        "fields": FIELDS,
        "rounds": validate_schedule(args.c, args.schedule),
        "profiles": {},
    }
    heads = defaultdict(list)
    evidence = []
    prompt = {}
    settings = []
    for profile, directory, control in [("38b", args.b, args.full_b), ("38c", args.c, args.full_c)]:
        config = load(directory / "settings.json")
        check(config["profile"] == profile and config["suites"] == ["reason"], "Wrong profile or fixture")
        check(
            config["env"] == load(BENCH / "results" / (profile + ".json"))["settings"]["env"],
            "Launch settings differ from original",
        )
        check(summary["stations"] == load(directory / "spans.json"), "Mismatched record locations")
        settings.append(config)
        observations = {}
        for info, data in read_trace(directory):
            case = info["request"]
            prefix = data[0][:WIDTH, :, :, :, 0, :]
            if profile == "38b":
                prompt[case] = prefix.copy()
            else:
                check(np.allclose(prompt[case], prefix, rtol=5e-5, atol=1e-8), "Prompt attention mismatch")
                data[-1]["max_prompt_mass_difference"] = float(np.max(np.abs(prompt[case] - prefix)))
            observations[case] = summarize(profile, info, data, visible, heads, evidence)
        summary["profiles"][profile] = {
            "requests": observations,
            "dense_control": dense_check(control, profile),
        }
    check(settings[0]["hashes"] == settings[1]["hashes"], "Use identical probe binaries")
    check(settings[0]["snapshots"] == settings[1]["snapshots"], "The KV snapshots differ")
    (snapshot,) = settings[0]["snapshots"].values()
    summary.update(
        libraries=settings[0]["hashes"],
        snapshot={
            k: snapshot[k]
            for k in ("file", "bytes", "sha256", "prefix_sha256", "target_sha256", "draft_sha256", "creator")
        },
    )
    check(
        snapshot["sha256"] == "532a8276b850e57bf67ee7ec6372bf4a809dfb40e1433f76f73b3024ab6278e7",
        "Wrong snapshot",
    )
    ref = summary["profiles"]["38c"]["requests"]
    summary["refresh_controls"] = refresh_checks(args.refresh_root, ref["reason-indirect_depot"])
    summary["single_batch"] = single_checks(args.once, ref)
    args.out.mkdir(parents=True)
    np.savez_compressed(args.out / "heads.npz", **{k: np.stack(v) for k, v in heads.items()})
    with (args.out / "attention.csv").open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(evidence[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(evidence)
    (args.out / "rounds.txt").write_bytes(args.schedule.read_bytes())
    summary["sha256"] = {
        n: hashlib.sha256((args.out / n).read_bytes()).hexdigest()
        for n in ("attention.csv", "heads.npz", "rounds.txt")
    }
    (args.out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n"
    )
    for row in evidence:
        if row["view"] == "first_start":
            print(
                row["profile"],
                row["target"],
                row["station"],
                row["record_pct"],
                row["rescore_record_pct"],
                row["code_visible"],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for opt in ("b", "c", "schedule", "full-b", "full-c", "refresh-root", "once", "out"):
        parser.add_argument("--" + opt, required=True, type=Path)
    export(parser.parse_args())
