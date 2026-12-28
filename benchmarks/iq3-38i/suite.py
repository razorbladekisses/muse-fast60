"""Fixed prompts and checks for real-prefix replays. No model output is executed."""
import array
import ast
import json
from pathlib import Path
import re
import sys

WIDTH = 1_048_576
PREFIX = {"empty": 0, "262k": 253952, "512k": 516096, "1m": 1040384}
PYTHON = {
    "lru": "Implement a Python LRU cache in a single runnable .py file with configurable capacity, O(1) lookups and automatic eviction. Include get, put, and delete methods, type hints, unit tests and brief complexity comments. Use only the standard library. Return only the complete Python code.",
    "intervals": "Write a single runnable Python file defining merge_intervals(intervals) for unsorted closed integer intervals. Merge overlapping ranges including shared endpoints, reject reversed ranges with ValueError, and leave input untouched. Include type hints, complexity comments and unittest tests for empty, duplicate, nested, disjoint, touching and reversed cases. Use only the standard library. Return only the complete Python code.",
    "toposort": "Implement a deterministic topological sort in a single runnable Python file. Define build_order(dependencies) where the input maps task names to lists of prerequisite names. Include prerequisites that are absent as keys, deduplicate edges, choose the lexicographically first ready task and raise ValueError on cycles. Use only the standard library. Include type hints, concise complexity comments and unit tests for branching, duplicates, missing keys and cycles. Return only the complete Python code.",
    "stream": "Implement a streaming log aggregator in one runnable Python file. Define summarize(lines) that accepts an iterable of JSON lines with fields service (non-empty string), status (HTTP integer 100 through 599) and latency_ms (finite nonnegative number). Return a pair containing a per-service dictionary of count, errors (5xx), and mean_ms plus the number of skipped malformed lines. Use one pass, bounded memory per service, type hints, and unittest tests that cover invalid data, multiple services and a generator. Use only the standard library. Return only the complete Python code.",
}
EXPECTED = {"lru": {"get", "put", "delete"}, "intervals": {"merge_intervals"},
            "toposort": {"build_order"}, "stream": {"summarize"}}
TASKS = ("prefill", *PYTHON, "lookup")
CAP = {**dict.fromkeys(PYTHON, 7808), "prefill": 1, "lookup": 2048}
END = "\n\n===== END OF SOURCE EXCERPTS =====\n"
CLOSE = "<|eot|><|start|>assistant"


def load(path):
    return json.loads(Path(path).read_bytes())


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def code_check(task, text):
    fence = re.search(r"(?ms)^\s*\x60{3}(?:python3?|py)?[ \t]*\r?\n(.*?)^\s*\x60{3}\s*$", text)
    source = (fence.group(1) if fence else text).strip()
    try:
        tree = ast.parse(source, filename="<reply>")
        compile(tree, "<reply>", "exec", dont_inherit=True)
    except (SyntaxError, ValueError, RecursionError) as exc:
        return {"syntax": False, "error": str(exc)[:120], "api": False, "tests": False}
    names = {node.name for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    tests = any(x.startswith("test") for x in names) or any(isinstance(node, ast.Assert) for node in ast.walk(tree))
    return {"syntax": bool(tree.body), "api": EXPECTED[task] <= names, "tests": tests}


class Fixture:
    def __init__(self, root, label):
        self.label = label
        self.n = PREFIX[label]
        d = root / "38f" / (label if self.n else "262k")
        corpus = load(d / "corpus.json")
        raw = (d / "prefix.i32").read_bytes()
        require(len(raw) == 4 * corpus["tokens"] and corpus["closing"] == CLOSE, "Bad prefix metadata")
        a = array.array("i")
        a.frombytes(raw)
        if sys.byteorder == "big":
            a.byteswap()
        require(a.itemsize == 4 and min(a) >= 0, "Bad token file")
        self.prefix = a.tolist() if self.n else []
        self.prefill = a[8192:12288].tolist() if self.n else a[:4096].tolist()
        require(len(self.prefix) == self.n and len(self.prefill) == 4096, "Unexpected prefix length")
        self.snapshot = None
        self.old_lru = None
        if self.n:
            name = load(d / "cache.json")["filename"]
            require(re.fullmatch(re.escape(label) + r"-[a-zA-Z0-9_-]+\.bin", name), "Unsafe slot name")
            cache = (root / "kv").resolve(strict=True)
            self.snapshot = (cache / name).resolve(strict=True)
            require(self.snapshot.parent == cache and self.snapshot.name == name, "Unexpected slot path")
            self.size = self.snapshot.stat().st_size
            require(self.size > self.n * 3000, "Incomplete slot")
            self.lookup = load(d / "lookup.json")
            old = load(d / "python.json")
            require(old["question"] == PYTHON["lru"], "LRU text mismatch")
            self.old_lru = old["suffix"]
            require([x["path"] for x in corpus["probes"]] == self.lookup["expected"], "Wrong probes")
        else:
            self.lookup = load(root / "remaining38f/performance/empty-retry-2048/lookup.json")
        require(len(self.lookup["expected"]) == 3, "Missing retrieval reference")

    def inputs(self, api, task):
        def tokens(text, special=False, bos=False):
            return api("tokenize", dict(content=text, add_special=bos, parse_special=special))["tokens"]
        if task == "prefill":
            return self.prefill
        question = self.lookup["question"] if task == "lookup" else PYTHON[task]
        closing = tokens(CLOSE + " to=user<|message|>", True)
        if self.n:
            tail = tokens(END + question) + closing
            if task in ("lru", "lookup"):
                reference = self.old_lru if task == "lru" else self.lookup["suffix"]
                require(reference == tail, "Question differs from the recorded token sequence")
            return tail
        marker = "MUSE_CODE_BODY_974213"
        template = api("apply-template", dict(messages=[dict(role="user", content=marker)]))["prompt"]
        template = re.sub(r"(?m)^Current date: \d{4}-\d{2}-\d{2}\.", "Current date: 2026-12-24.", template)
        before, after = template.split(marker)
        require(after == CLOSE, "Unexpected token template")
        return tokens(before, True, True) + tokens(question) + closing
