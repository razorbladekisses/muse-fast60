"""Small independent behavior checks for reviewed Python implementations.

These functions accept a reviewed callable. No generated files are imported.
"""
from copy import deepcopy
import math


def raises_value_error(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return True
    return False


def check_lru(factory):
    def missing(cache, key, previous):
        try:
            value = cache.get(key)
        except LookupError:
            return True
        # The prompt leaves the missing-value sentinel unspecified.
        return value != previous

    cache = factory(2)
    cache.put("a", 11)
    cache.put("b", 22)
    assert cache.get("a") == 11
    cache.put("c", 33)
    assert missing(cache, "b", 22)
    assert cache.get("a") == 11 and cache.get("c") == 33
    cache.put("a", 44)
    assert cache.get("a") == 44
    cache.put("d", 55)
    assert missing(cache, "c", 33)
    cache.delete("a")
    assert missing(cache, "a", 44)
    assert cache.get("d") == 55
    one = factory(1)
    one.put("a", 111)
    one.put("b", 222)
    assert missing(one, "a", 111) and one.get("b") == 222


def check_intervals(merge):
    values = [(12, 17), (1, 3), (3, 4), (1, 3), (-3, -1), (4, 7), (2, 2), (20, 20), (12, 13)]
    saved = deepcopy(values)
    assert list(merge([])) == []
    assert [tuple(pair) for pair in merge(values)] == [(-3, -1), (1, 7), (12, 17), (20, 20)]
    assert values == saved
    assert raises_value_error(merge, [(1, 4), (9, 5)])


def check_toposort(order):
    assert list(order({})) == []
    data = {"z": ["a", "a", "b"], "c": ["a"], "b": ["d"], "g": []}
    assert list(order(data)) == ["a", "c", "d", "b", "g", "z"]
    assert list(order({"final": ["third", "first", "second"]})) == ["first", "second", "third", "final"]
    assert raises_value_error(order, {"a": ["b"], "b": ["a"]})
    assert raises_value_error(order, {"a": ["a"]})


def check_stream(summarize):
    assert summarize(iter(())) == ({}, 0)
    valid = [
        '{"service":"a","status":200,"latency_ms":3.5}',
        '{"service":"b","status":599,"latency_ms":0}',
        '{"service":"a","status":500,"latency_ms":6.5}',
        '{"service":"a","status":499,"latency_ms":20}',
    ]
    invalid = [
        'broken', '{}', 'null', '[]',
        '{"service":"","status":200,"latency_ms":4}',
        '{"service":"b","status":600,"latency_ms":4}',
        '{"service":"b","status":99,"latency_ms":4}',
        '{"service":"b","status":"200","latency_ms":4}',
        '{"service":"b","status":200,"latency_ms":-1}',
        '{"service":"b","status":200,"latency_ms":1e9999}',
    ]
    stats, skipped = summarize(s + "\n" for s in valid + invalid)
    assert skipped == len(invalid)
    assert set(stats) == {"a", "b"}
    for service, count, mean in [("a", 3, 10.), ("b", 1, 0.)]:
        item = stats[service]
        assert item["count"] == count and item["errors"] == 1
        assert math.isclose(item["mean_ms"], mean, abs_tol=1e-9)
