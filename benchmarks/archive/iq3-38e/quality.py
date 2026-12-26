"""Check visible benchmark answers with independent tests and a restricted worker."""
from __future__ import annotations

import argparse
import ast
from collections import Counter, OrderedDict, defaultdict, deque
from hashlib import sha256
from itertools import permutations, product
import json
from pathlib import Path
from random import Random
import re
import subprocess
import sys


CASES = ("lru", "toposort", "lighthouse", "train")
MAX_TEXT = 100_000
FENCE = re.compile(r"^ *\x60{3}(?:python|py)?[ \t]*\n(.*?)^ *\x60{3}[ \t]*$", re.M | re.S | re.I)


class Unsupported(ValueError):
    """Source outside the expression and statement subset used by these fixtures."""


PURE = {
    "__build_class__": __build_class__,
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
    "enumerate": enumerate, "filter": filter, "frozenset": frozenset, "int": int,
    "isinstance": isinstance, "iter": iter, "len": len, "list": list, "map": map,
    "max": max, "min": min, "next": next, "object": object, "range": range,
    "repr": repr, "reversed": reversed, "set": set, "sorted": sorted, "str": str,
    "sum": sum, "super": super, "tuple": tuple, "zip": zip,
    "Exception": Exception, "IndexError": IndexError, "KeyError": KeyError,
    "RuntimeError": RuntimeError, "StopIteration": StopIteration,
    "TypeError": TypeError, "ValueError": ValueError, "AssertionError": AssertionError,
    "staticmethod": staticmethod, "classmethod": classmethod, "property": property,
}
IMPORTS = {
    "collections": {"OrderedDict": OrderedDict, "deque": deque, "defaultdict": defaultdict, "Counter": Counter},
    "collections.abc": {"Hashable": (str, int, float, tuple, frozenset), "Mapping": dict, "Iterable": (list, dict, set, tuple, range)},
    "typing": {},
}
IMPORTS["typing"].update(IMPORTS["collections.abc"])
ANNOTATION_NAMES = set("Any Callable Dict Generic Hashable Iterable Iterator List Mapping MutableMapping Optional Sequence Set Tuple TypeVar Union".split())
MAGIC = {"__init__", "__len__", "__contains__", "__repr__"}
METHODS = set("""
    add append appendleft clear copy count delete discard extend extendleft get index insert
    fromkeys items keys move_to_end peek pop popitem popleft put remove reverse rotate setdefault
    sort update values
""".split())
REFLECTION_PREFIX = ("ag_", "co_", "cr_", "f_", "func_", "gi_", "im_", "tb_")
NODES = tuple(getattr(ast, name) for name in """
    AnnAssign Assert Assign Attribute AugAssign BinOp BoolOp Break Call ClassDef Compare
    Constant Continue Delete Dict DictComp ExceptHandler Expr For FormattedValue FunctionDef
    GeneratorExp If IfExp JoinedStr Lambda List ListComp Module Name Pass Raise Return Set
    SetComp Slice Starred Subscript Try Tuple UnaryOp While Yield YieldFrom arg arguments
    comprehension keyword Load Store Del Add Sub Mult FloorDiv Div Mod BitOr BitAnd BitXor
    LShift RShift UAdd USub Not Invert And Or Eq NotEq Lt LtE Gt GtE Is IsNot In NotIn
""".split())


def challenge_tree(text):
    blocks = FENCE.findall(text)
    return ast.parse(blocks[0] if blocks else text.strip())


def source_subset(tree):
    bindings = {}
    clean = []
    class_members = set()
    for stmt in tree.body:
        if isinstance(stmt, ast.ImportFrom):
            if stmt.module == "__future__" and not stmt.level and all(a.name == "annotations" for a in stmt.names):
                continue
            if stmt.level or stmt.module not in IMPORTS:
                raise Unsupported("import")
            for alias in stmt.names:
                target = alias.asname or alias.name
                if not safe_name(target):
                    raise Unsupported("import alias")
                module = IMPORTS[stmt.module]
                if alias.name in module:
                    bindings[target] = module[alias.name]
                elif stmt.module == "typing" and alias.name in ANNOTATION_NAMES:
                    continue
                else:
                    raise Unsupported("import member")
        elif isinstance(stmt, ast.Import) and all(a.name == "unittest" and not a.asname for a in stmt.names):
            continue
        elif isinstance(stmt, ast.If) and is_main_guard(stmt):
            continue
        elif isinstance(stmt, ast.Assign) and (
            all(isinstance(t, ast.Name) and t.id == "__all__" for t in stmt.targets)
            or isinstance(stmt.value, ast.Call) and isinstance(stmt.value.func, ast.Name)
            and stmt.value.func.id == "TypeVar"
        ):
            continue
        elif isinstance(stmt, ast.ClassDef):
            if any(isinstance(base, ast.Attribute) and isinstance(base.value, ast.Name)
                   and base.value.id == "unittest" and base.attr == "TestCase" for base in stmt.bases):
                continue
            stmt.bases = [base for base in stmt.bases if not (
                isinstance(base, ast.Subscript) and isinstance(base.value, ast.Name)
                and base.value.id == "Generic"
            )]
            if stmt.decorator_list or stmt.keywords or any(
                not isinstance(base, ast.Name) or base.id not in {"object", "ValueError", "Exception", "RuntimeError"}
                for base in stmt.bases
            ):
                raise Unsupported("class definition")
            for node in ast.walk(stmt):
                if isinstance(node, ast.FunctionDef) and safe_name(node.name):
                    class_members.add(node.name)
                elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store) and (
                    isinstance(node.value, ast.Name) and node.value.id == "self" and safe_name(node.attr)
                ):
                    class_members.add(node.attr)
            clean.append(stmt)
        else:
            clean.append(stmt)

    tree.body = clean or [ast.Pass(lineno=1, col_offset=0)]
    for node in ast.walk(tree):
        if not isinstance(node, NODES):
            raise Unsupported(type(node).__name__)
        if isinstance(node, ast.Name) and not safe_name(node.id):
            raise Unsupported("reserved name")
        if isinstance(node, ast.arg) and not safe_name(node.arg):
            raise Unsupported("reserved argument")
        if isinstance(node, ast.ClassDef) and (
            node not in clean or not safe_name(node.name)
        ):
            raise Unsupported("nested or reserved class")
        super_init = isinstance(node, ast.Attribute) and node.attr == "__init__" and (
            isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "super" and not node.value.args and not node.value.keywords
            and isinstance(node.ctx, ast.Load)
        )
        if isinstance(node, ast.Attribute) and not super_init and (
            not safe_name(node.attr) or node.attr.startswith(REFLECTION_PREFIX)
            or node.attr not in (METHODS | class_members)
        ):
            raise Unsupported("attribute " + node.attr)
        if isinstance(node, ast.FunctionDef) and (
            not (safe_name(node.name) or node.name in MAGIC)
            or any(not isinstance(d, ast.Name) or d.id not in {"staticmethod", "classmethod", "property"} for d in node.decorator_list)
        ):
            raise Unsupported("function definition")
        if isinstance(node, ast.ExceptHandler) and node.name and not safe_name(node.name):
            raise Unsupported("exception alias")
        if isinstance(node, ast.keyword) and (node.arg is None or not safe_name(node.arg)):
            raise Unsupported("keyword expansion")
    return tree, bindings


def safe_name(name):
    return "__" not in name and not name.startswith(REFLECTION_PREFIX)


def is_main_guard(stmt):
    test = stmt.test
    return isinstance(test, ast.Compare) and isinstance(test.left, ast.Name) and (
        test.left.id == "__name__" and len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq)
        and isinstance(test.comparators[0], ast.Constant) and test.comparators[0].value == "__main__"
    )


def test_cache(cache):
    passed = {}

    def zero_capacity():
        # The prompt does not prescribe a constructor error. A working
        # capacity-zero cache can also evict immediately on every write.
        try:
            c = cache(0)
        except (ValueError, TypeError):
            return
        for key, value in (("a", 1), ("a", 2), ("b", 3)):
            c.put(key, value)
            assert c.get(key) is None
            if hasattr(type(c), "__len__"):
                assert len(c) == 0
        removed = c.delete("a")
        if isinstance(removed, bool):
            assert not removed
        assert c.get("a") is None and c.get("b") is None

    passed["zero_capacity"] = trial(zero_capacity)

    def updates_and_removes():
        c = cache(2)
        c.put("a", "A")
        c.put("b", "B")
        c.put("a", None)
        c.put("c", "C")
        assert c.get("b") is None and c.get("a") is None and c.get("c") == "C"
        c.delete("c")
        assert c.get("c") is None
        c.put("d", 0)
        assert c.get("d") == 0

    passed["updates_and_removes"] = trial(updates_and_removes)
    rng = Random(903)
    for capacity in (1, 2, 3, 7, 17):
        sequence = [(rng.choice("gppd"), rng.randrange(21)) for _ in range(2000)]

        def randomized():
            c = cache(capacity)
            values, order = {}, []
            for i, (op, key) in enumerate(sequence):
                if op == "g":
                    assert c.get(key) == values.get(key)
                    if key in values:
                        order.remove(key)
                        order.append(key)
                elif op == "p":
                    if key in values:
                        order.remove(key)
                    elif len(values) == capacity:
                        del values[order.pop(0)]
                    order.append(key)
                    values[key] = i
                    c.put(key, i)
                else:
                    removed = c.delete(key)
                    if isinstance(removed, bool):
                        assert removed == (key in values)
                    if key in values:
                        order.remove(key)
                        del values[key]
                if hasattr(type(c), "__len__"):
                    assert len(c) == len(values)
            for key in range(21):
                assert c.get(key) == values.get(key)

        passed[f"random_capacity_{capacity}"] = trial(randomized)
    return passed


def trial(check):
    try:
        check()
    except Exception:
        return False
    return True


def test_sort(namespace, signature):
    sort = namespace["topological_sort"]
    first, second, typed = signature

    def check(edges, present, explicit=False, cyclic=False):
        try:
            if typed or first in {"graph", "adjacency", "adjacency_list"}:
                graph = {n: [] for n in present} if explicit else {}
                for u, v in edges:
                    graph.setdefault(u, []).append(v)
                result = list(sort(graph))
            elif explicit and second:
                result = list(sort(edges, **{second: present}))
            else:
                result = list(sort(edges))
        except Exception as e:
            cycle_error = namespace.get("CycleError", ValueError)
            return cyclic and (
                (isinstance(cycle_error, type) and isinstance(e, cycle_error))
                or any("cycle" in c.__name__.lower() for c in type(e).__mro__)
                or "cycl" in str(e).lower()
            )
        if cyclic or len(result) != len(present) or set(result) != set(present):
            return False
        positions = {k: i for i, k in enumerate(result)}
        return all(positions[u] < positions[v] for u, v in edges)

    cases = {
        "empty": check([], []),
        "single_edge_implicit": check([(1, 2)], [1, 2]),
        "duplicate_edges": check([(1, 2), (1, 2), (2, 3)], [1, 2, 3]),
        "disconnected": check([("a", "b"), (2, 3)], ["a", "b", 2, 3]),
        "isolated_nodes": check([("a", "b")], ["a", "b", "c"], explicit=True) if typed or second else None,
        "self_loop": check([(1, 1)], [1], cyclic=True),
        "cycle_with_tail": check([(1, 2), (2, 3), (3, 1), (3, 4)], [1, 2, 3, 4], cyclic=True),
    }
    nodes = tuple(range(4))
    arcs = list(product(nodes, repeat=2))
    acyclic = set()
    for p in permutations(nodes):
        mask = sum(1 << i for i, (a, b) in enumerate(arcs) if p.index(a) < p.index(b))
        part = mask
        while part:
            acyclic.add(part)
            part = (part - 1) & mask
    acyclic.add(0)
    correct = 0
    for mask in range(1 << len(arcs)):
        edges = [edge for i, edge in enumerate(arcs) if mask & (1 << i)]
        all_nodes = typed or second
        vertices = nodes if all_nodes else sorted({node for edge in edges for node in edge})
        correct += check(edges, vertices, explicit=all_nodes, cyclic=mask not in acyclic)
    return dict(cases=cases, exhaustive_correct=correct, exhaustive_total=1 << len(arcs))


def limit_worker():
    memory = 160 * 1024 * 1024
    if sys.platform == "win32":
        import ctypes as ct
        from ctypes import wintypes as w

        class BasicLimits(ct.Structure):
            _fields_ = [("process_time", ct.c_int64), ("job_time", ct.c_int64),
                        ("flags", w.DWORD), ("min_ws", ct.c_size_t), ("max_ws", ct.c_size_t),
                        ("active", w.DWORD), ("affinity", ct.c_size_t), ("priority", w.DWORD),
                        ("scheduling", w.DWORD)]

        class Limits(ct.Structure):
            _fields_ = [("basic", BasicLimits), ("io", ct.c_uint64 * 6),
                        ("process_memory", ct.c_size_t), ("job_memory", ct.c_size_t),
                        ("peak_process", ct.c_size_t), ("peak_job", ct.c_size_t)]

        win = ct.WinDLL("kernel32", use_last_error=True)
        win.CreateJobObjectW.argtypes, win.CreateJobObjectW.restype = [ct.c_void_p, w.LPCWSTR], w.HANDLE
        win.SetInformationJobObject.argtypes = [w.HANDLE, ct.c_int, ct.c_void_p, w.DWORD]
        win.GetCurrentProcess.restype = w.HANDLE
        win.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
        job = win.CreateJobObjectW(None, None)
        limits = Limits()
        limits.basic.flags = 0x100 | 0x8 | 0x2
        limits.basic.active = 1
        limits.basic.process_time = 30_000_000
        limits.process_memory = memory
        return job and win.SetInformationJobObject(job, 9, ct.byref(limits), ct.sizeof(limits)) and win.AssignProcessToJobObject(job, win.GetCurrentProcess())
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
    resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
    return True


def run_worker():
    report = None
    try:
        case, text = json.load(sys.stdin)
        tree = challenge_tree(text)
        sort = next((d for d in tree.body if isinstance(d, ast.FunctionDef) and d.name == "topological_sort"), None)
        signature = None
        if sort is not None:
            args = sort.args.posonlyargs + sort.args.args
            if not args:
                raise Unsupported("missing sort input")
            signature = args[0].arg, args[1].arg if len(args) > 1 else "", bool(
                args[0].annotation and "Mapping" in ast.unparse(args[0].annotation)
            )
        tree, bindings = source_subset(tree)
        import __future__
        program = compile(tree, "<candidate>", "exec", flags=__future__.annotations.compiler_flag, dont_inherit=True)
        if not limit_worker():
            raise Unsupported("worker limits unavailable")

        def audit(event, args):
            if event != "exec" or args[0] is not program:
                raise PermissionError("candidate audit")

        sys.addaudithook(audit)
        namespace = {"__name__": "candidate", "__builtins__": dict(PURE), **bindings}
        exec(program, namespace)
        if case == "lru":
            results = test_cache(namespace["LRUCache"])
            report = dict(cases=results, randomized_operations_planned=10000,
                          randomized_operations_passed=sum(2000 for k in results if k.startswith("random_") and results[k]),
                          passed=all(results.values()))
        elif signature is not None:
            report = test_sort(namespace, signature)
            report["passed"] = all(v is not False for v in report["cases"].values()) and report["exhaustive_correct"] == report["exhaustive_total"]
    except Unsupported as e:
        report = dict(status="unsupported", detail=str(e))
    except BaseException as e:
        report = dict(status="candidate_error", error=type(e).__name__)
    print(json.dumps(report or dict(status="entry_point_missing")))


def check(case: str, text: str, finish_reason=None) -> dict:
    """Evaluate one visible answer. Prose checks do not score literary quality."""
    if case not in CASES:
        raise ValueError("unknown case")
    result = {"sha256": sha256(text.encode("utf-8")).hexdigest(), "finish_reason": finish_reason}
    if len(text) > MAX_TEXT:
        return dict(result, status="too_large")
    if case in ("lighthouse", "train"):
        words = re.findall(r"\b\w+(?:['’-]\w+)*\b", text.lower())
        phrases = Counter(zip(*(words[i:] for i in range(8))))
        terms = ("lighthouse", "stair") if case == "lighthouse" else ("train", "border", "winter")
        return dict(result, words=len(words), near_900_words=810 <= len(words) <= 990,
                    opening_dialogue=bool(re.match(r'^\s*["“‘\'—–]', text)),
                    setting_keywords={term: term in text.lower() for term in terms},
                    complete_sentence=bool(re.search(r'[.!?…]["”’\']*[ *\n]*$', text)),
                    most_repeated_8_words=max(phrases.values(), default=0),
                    surprise_ending="requires reading")
    try:
        tree = challenge_tree(text)
        all_blocks = FENCE.findall(text)
        test_methods = set()
        for block in all_blocks or [text]:
            try:
                test_tree = ast.parse(block.strip())
            except SyntaxError:
                continue
            test_methods.update(n.name for n in ast.walk(test_tree)
                                if isinstance(n, ast.FunctionDef) and n.name.startswith("test_"))
        result.update(parseable=True, model_test_methods=len(test_methods))
        required = {"get", "put", "delete"} if case == "lru" else {"topological_sort"}
        names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        result["entry_points_present"] = required <= names
    except (RecursionError, SyntaxError, ValueError):
        return dict(result, parseable=False, passed=False)
    try:
        run = subprocess.run([sys.executable, "-I", "-S", "-B", str(Path(__file__).resolve()), "--worker"],
                             input=json.dumps([case, text]), capture_output=True, text=True,
                             timeout=8, check=False)
        worker = json.loads(run.stdout) if run.returncode == 0 else {"status": "worker_exit", "code": run.returncode}
    except subprocess.TimeoutExpired:
        worker = {"status": "worker_timeout"}
    except json.JSONDecodeError:
        worker = {"status": "worker_output_invalid"}
    return dict(result, **worker)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="+", help="Result directories with named visible-answer files")
    args = parser.parse_args()
    report = {}
    for path in args.results:
        manifest = path / "report.json"
        metadata = json.loads(manifest.read_bytes()).get("results", {}) if manifest.exists() else {}
        report[str(path)] = {}
        for case in CASES:
            source = path / (case + ".txt")
            if source.is_file():
                report[str(path)][case] = check(
                    case, source.read_text(encoding="utf-8"), metadata.get(case, {}).get("stop")
                )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        run_worker()
    else:
        main()
