import json
from pathlib import Path

import pytest

from agentkit.tools import ToolCache
from agentkit.tools.cache import cache_key
from tests.tools.test_base import EchoTool, make


class Clock:
    def __init__(self) -> None:
        self.now = 1_000_000.0

    def __call__(self) -> float:
        return self.now


def test_key_is_order_independent_and_tool_specific() -> None:
    assert cache_key("t", {"a": 1, "b": 2}) == cache_key("t", {"b": 2, "a": 1})
    assert cache_key("t", {"a": 1}) != cache_key("u", {"a": 1})
    assert cache_key("t", {"a": 1}) != cache_key("t", {"a": 2})


def test_put_get_and_expiry(tmp_path: Path) -> None:
    clock = Clock()
    cache = ToolCache(tmp_path, ttl_seconds=60, clock=clock)
    assert cache.get("t", {"q": "x"}) is None
    cache.put("t", {"q": "x"}, [{"v": 1}])
    assert cache.get("t", {"q": "x"}) == [{"v": 1}]
    clock.now += 61
    assert cache.get("t", {"q": "x"}) is None


def test_corrupt_or_foreign_entries_are_misses(tmp_path: Path) -> None:
    cache = ToolCache(tmp_path, ttl_seconds=60)
    cache.put("t", {"q": "x"}, [1])
    (path,) = (tmp_path / "t").glob("*.json")
    path.write_text("{not json")
    assert cache.get("t", {"q": "x"}) is None
    path.write_text(json.dumps({"format": 999, "created_at": 0, "data": [1]}))
    assert cache.get("t", {"q": "x"}) is None


def test_unwritable_directory_does_not_raise(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("not a directory")
    ToolCache(blocker, ttl_seconds=60).put("t", {"q": "x"}, [1])  # logged, not raised


def cached_tool(tmp_path: Path, failures=None) -> EchoTool:
    tool, _ = make(failures, cache=ToolCache(tmp_path, ttl_seconds=3600))
    return tool


def test_second_identical_call_served_from_cache(tmp_path: Path) -> None:
    tool = cached_tool(tmp_path)
    first, second = tool.run({"text": "hi"}), tool.run({"text": "hi"})
    assert tool.calls == 1
    assert (first.cached, second.cached) == (False, True)
    assert second.data == first.data


def test_defaults_are_part_of_the_key(tmp_path: Path) -> None:
    tool = cached_tool(tmp_path)
    tool.run({"text": "hi"})
    tool.run({"text": "hi", "repeat": 1})  # same as the default → cache hit
    tool.run({"text": "hi", "repeat": 2})  # different → miss
    assert tool.calls == 2


def test_failures_are_not_cached(tmp_path: Path) -> None:
    from agentkit.tools import ToolError

    tool = cached_tool(tmp_path, [ToolError("down")])
    assert not tool.run({"text": "hi"}).ok
    assert tool.run({"text": "hi"}).ok
    assert tool.calls == 2


class FixedTool(EchoTool):
    """Returns `result` every time, counting calls."""

    result: object = None

    def _run(self, args) -> object:
        self.calls += 1
        return self.result


def fixed_tool(tmp_path: Path, result: object, **attrs) -> FixedTool:
    cls = type("Fixed", (FixedTool,), {"result": result, **attrs})
    return cls(cache=ToolCache(tmp_path, ttl_seconds=3600), sleep=lambda _s: None)


# --- Empty results are never cached (they may improve on the next call) --------


@pytest.mark.parametrize("empty", [[], {}, "", None], ids=["list", "dict", "str", "none"])
def test_empty_results_are_not_cached(tmp_path: Path, empty: object) -> None:
    tool = fixed_tool(tmp_path, empty)
    first, second = tool.run({"text": "x"}), tool.run({"text": "x"})
    assert first.ok and second.ok
    assert not second.cached
    assert tool.calls == 2
    assert not list(tmp_path.rglob("*.json"))  # nothing written


def test_empty_result_does_not_hide_a_later_real_one(tmp_path: Path) -> None:
    fixed_tool(tmp_path, []).run({"text": "x"})
    later = fixed_tool(tmp_path, [{"hit": 1}])
    assert later.run({"text": "x"}).data == [{"hit": 1}]
    assert later.run({"text": "x"}).cached


# --- cache_version is part of the key ---------------------------------------------


def test_cache_version_is_stored_in_the_key(tmp_path: Path) -> None:
    fixed_tool(tmp_path, [1], cache_version=3).run({"text": "x"})
    (entry,) = (json.loads(p.read_text()) for p in tmp_path.rglob("*.json"))
    assert entry["args"] == {"args": {"text": "x", "repeat": 1}, "v": 3}


def test_cache_version_bump_invalidates_old_entries(tmp_path: Path) -> None:
    class EchoV2(EchoTool):
        cache_version = 2

    cached_tool(tmp_path).run({"text": "hi"})
    newer = EchoV2(cache=ToolCache(tmp_path, ttl_seconds=3600), sleep=lambda _s: None)
    result = newer.run({"text": "hi"})
    assert not result.cached
    assert newer.calls == 1
    assert newer.run({"text": "hi"}).cached  # v2 entries are cached in turn


def test_same_version_shares_entries_across_instances(tmp_path: Path) -> None:
    cached_tool(tmp_path).run({"text": "hi"})
    fresh = cached_tool(tmp_path)
    assert fresh.run({"text": "hi"}).cached
    assert fresh.calls == 0
