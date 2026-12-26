"""Check the paired 20-task HumanEval+ sample in CPython on WASI (wasmtime 51)."""
import argparse
import ast
import csv
import json
from pathlib import Path
import re
import tempfile

from coding import SAMPLE, PREFIX, digest, read_cases

# The selected reference tests use NumPy only for checking scalar floats and lists.
# The WASI Python runtime includes the standard library but no native extensions.
COMPARISONS = """
class np:
    class ndarray: pass
    float32 = float64 = float
    @staticmethod
    def allclose(a, b, rtol, atol):
        if isinstance(b, (list, tuple)):
            return len(a) == len(b) and all(np.allclose(x, y, rtol, atol) for x, y in zip(a, b))
        return a == b or abs(a-b) <= atol + rtol * abs(b)
"""
FENCE = re.compile(r"^\s*\x60{3}(?:python|py)?[ \t]*\n(.*?)^\s*\x60{3}[ \t]*$", re.I | re.M | re.S)


class Runner:
    def __init__(self, runtime):
        import wasmtime as w
        self.w = w
        self.runtime = runtime.resolve(strict=True)
        cfg = w.Config()
        cfg.consume_fuel = True
        cfg.cache = True
        self.engine = w.Engine(cfg)
        self.mod = w.Module.from_file(self.engine, str(self.runtime / "python.wasm"))
        self.link = w.Linker(self.engine)
        self.link.define_wasi()

    def check(self, case, text):
        name = case["entry_point"]
        sources = FENCE.findall(text)
        code = next((s for s in sources if "def " + name in s), text)
        try:
            tree = ast.parse(code)
        except (SyntaxError, ValueError, RecursionError):
            return "syntax"
        if not any(isinstance(n, ast.FunctionDef) and n.name == name for n in tree.body):
            return "missing_function"
        tests = case["test"].replace("import numpy as np", COMPARISONS)
        program = "from typing import *\n" + code + "\n" + tests + "\ncheck(" + name + ")\nprint('CHECK_FINISHED')\n"
        status, tail = self.invoke({"run.py": program}, name)
        if status == "ok":
            return "pass" if tail.rstrip().endswith(b"CHECK_FINISHED") else "incomplete"
        return status

    def invoke(self, files, name):
        # Only WASI has access to the two read-only mounts. No inherited
        # environment, host imports, network, writable directories or stdin.
        w = self.w
        with tempfile.TemporaryDirectory() as tmp:
            for filename, content in files.items():
                if filename not in ("run.py", "toposort.py", "topological_sort.py", "lru_cache.py", "lru.py"):
                    raise ValueError("Unexpected guest module")
                (Path(tmp) / filename).write_text(content, encoding="utf8")
            wc = w.WasiConfig()
            wc.argv = ["python", "-B", "-S", "/bench/run.py"]
            wc.env = [("PYTHONHOME", "/runtime"), ("PYTHONUTF8", "1")]
            wc.preopen_dir(str(self.runtime / "lib"), "/runtime/lib", False)
            wc.preopen_dir(tmp, "/bench", False)
            tail = bytearray()
            def collect(data):
                tail.extend(data[-4096:])
                del tail[:-4096]
                return len(data)
            wc.stdout_custom = collect
            wc.stderr_custom = collect
            store = w.Store(self.engine)
            store.set_wasi(wc)
            store.set_limits(memory_size=256 * 1024**2)
            store.set_fuel(1_800_000_000_000 if name == "special_factorial" else 80_000_000_000)
            try:
                instance = self.link.instantiate(store, self.mod)
                instance.exports(store)["_start"](store)
                return "ok", bytes(tail)
            except (w.Trap, w.WasmtimeError) as error:
                if "fuel" in str(error).lower():
                    return "fuel_limit", bytes(tail)
                return ("assertion" if b"AssertionError" in tail else "runtime"), bytes(tail)
            finally:
                store.close()


def score(runner, cases, folders):
    rows = []
    prompts = {}
    for label, folder in zip(("38d", "38e"), folders):
        run = json.loads((folder / "run.json").read_bytes())
        assert run["profile"] == label and run["finished"] and run["suite"] == "coding"
        assert run["reasoning_budget_tokens"] == 1024
        log = (folder / "server.log").read_text(encoding="utf8", errors="replace")
        assert re.findall(r"activated, budget=(\d+) tokens", log) == ["1024"] * len(SAMPLE)
        out = folder / "sample-170"
        results = json.loads((out / "report.json").read_bytes())["results"]
        assert list(results) == ["case-" + str(n) for n in SAMPLE]
        for index, item in cases.items():
            task = "case-" + str(index)
            data = results[task]
            text = (out / (task + ".txt")).read_bytes().decode("utf8")
            t = data["timings"]
            assert not t["cache_n"] and data["seed"] == index + 170000
            assert digest(text) == data["visible_hash"]
            assert digest(PREFIX + item["prompt"]) == data["user_text_sha256"]
            assert prompts.setdefault(index, t["prompt_n"]) == t["prompt_n"]
            outcome = runner.check(item, text) if data["stop"] == "stop" else "truncated"
            rows.append(dict(profile=label, case=item["task_id"], seed=data["seed"], outcome=outcome,
                             reasoning_budget_tokens=run["reasoning_budget_tokens"],
                             prompt_tokens=t["prompt_n"], output_tokens=t["predicted_n"],
                             decode_ms=t["predicted_ms"], accepted=t.get("draft_n_accepted", 0),
                             proposed=t.get("draft_n", 0), stop=data["stop"],
                             prompt_sha256=data["user_text_sha256"], answer_sha256=digest(text)))
            print(label, item["task_id"], outcome, flush=True)
        print(label, sum(r["outcome"] == "pass" for r in rows if r["profile"] == label), "/", len(cases))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", required=True, type=Path)
    parser.add_argument("--runtime", required=True, type=Path, help="Trusted CPython WASI directory with python.wasm and lib/")
    parser.add_argument("--out", type=Path, help="New CSV file")
    parser.add_argument("folders", type=Path, nargs="*", help="38d, then 38e. Omit both to validate reference solutions.")
    args = parser.parse_args()
    if not __debug__ or (len(args.folders), bool(args.out)) not in ((0, False), (2, True)):
        parser.error("Use normal Python. Provide both runs and --out, or omit all three")
    cases = read_cases(args.cases)
    runner = Runner(args.runtime)
    for task in cases.values():
        result = runner.check(task, task["prompt"] + task["canonical_solution"])
        if result != "pass":
            raise RuntimeError(f"Reference solution failed for {task['task_id']}. Outcome {result}")
    print(f"{len(cases)} reference solutions passed", flush=True)
    if args.folders:
        rows = score(runner, cases, args.folders)
        with args.out.open("x", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
