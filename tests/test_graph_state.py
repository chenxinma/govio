"""`govio.graph.graph_state.falkordb_node_ids` 的两态口径与 `--only` 端点门分支。

真机 e2e 实测（`docs/specs/graph.md`）：FalkorDB 的 bulk（rebuild）与 upsert 两条写图路径
之后 `` n.`:ID(<Label>)` `` 都是**节点属性**（属性值即 10 字符 node_id），而 `id(n)` 是引擎
内部**数字 id**。故实现为「属性非空纯字符串 → 采用；否则试 `id(n)`；`id(n)` 出现非字符串
值或为空 → `None`（无法校验）」。本文件用假客户端钉住：

1. 属性命中不回退；属性空/异常但 `id(n)` 给字符串 → 采用；
2. 属性给数字、`id(n)` 给数字/空、两条都异常 → `None`（数字内部 id **绝不**拿来比 node_id）；
3. 端点门两分支：`None` → 「无法可靠校验」且不写图；空集/部分命中仍走「端点缺失」。
"""

import dataclasses
from pathlib import Path

import pandas as pd

from govio.cli.meta import graph_ops
from govio.graph import graph_state as graph_state_module
from govio.graph.graph_state import falkordb_node_ids


class _FakeResult:
    def __init__(self, rows: list) -> None:
        self.result_set = rows


class _FakeGraph:
    """按顺序返回预设结果（行集或异常），并记录发出的查询。"""

    def __init__(self, *outcomes) -> None:
        self.outcomes = list(outcomes)
        self.queries: list[str] = []

    def query(self, query: str, params=None) -> _FakeResult:
        self.queries.append(query)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return _FakeResult(outcome)

    def native_queries(self) -> list[str]:
        """按 `id(n)` 回退的查询（属性口径之外的探测）。"""
        return [q for q in self.queries if "id(n)" in q]


class _FakeClient:
    def __init__(self, graph: _FakeGraph) -> None:
        self._graph = graph

    def select_graph(self, name: str) -> _FakeGraph:
        return self._graph


@dataclasses.dataclass
class _StubConfigManager:
    """打桩 ConfigManager：返回指定图配置（不读 ~/.govio/config.yaml）。"""

    config: dict

    def load(self) -> dict:
        return self.config


def _install(monkeypatch, graph: _FakeGraph) -> _FakeGraph:
    monkeypatch.setattr(
        graph_state_module, "FalkorDB", lambda host=None, port=None: _FakeClient(graph)
    )
    return graph


def _write_rel_csv(csv_dir: Path, start: str, end: str) -> None:
    pd.DataFrame(
        {
            ":START_ID(PhysicalTable)": [start],
            ":END_ID(PhysicalTable)": [end],
        }
    ).to_csv(csv_dir / "RELATES_TO.csv", index=False)


_GRAPH_CONFIG = {"falkordb": {"host": "h", "port": 1, "graph": "g"}}


# ---------------------------------------------------------------------------
# 两态返回：可靠结果
# ---------------------------------------------------------------------------


def test_falkordb_node_ids_uses_id_property_when_present(monkeypatch):
    """属性 `` `:ID(<Label>)` `` 命中（非空字符串）时直接用属性结果，不回退 `id(n)`。"""
    graph = _install(monkeypatch, _FakeGraph([["PT1"]]))

    found = falkordb_node_ids("h", 1, "g", {"PhysicalTable": {"PT1", "PT2"}})

    assert found == {"PhysicalTable": {"PT1"}}
    assert ":ID(PhysicalTable)" in graph.queries[0]
    assert graph.native_queries() == []


def test_falkordb_node_ids_uses_native_id_when_property_empty_and_strings(monkeypatch):
    """属性查询返回空集但仍拿到字符串型 `id(n)` → 采用（口径兼容的旧图）。"""
    graph = _install(monkeypatch, _FakeGraph([], [["PT1"]]))

    found = falkordb_node_ids("h", 1, "g", {"PhysicalTable": {"PT1", "PT2"}})

    assert graph.native_queries() == [
        "MATCH (n:PhysicalTable) WHERE id(n) IN $ids RETURN id(n)"
    ]
    assert found == {"PhysicalTable": {"PT1"}}


def test_falkordb_node_ids_falls_back_when_property_query_raises(monkeypatch):
    """属性查询异常（属性不存在/语法差异）→ 回退 `id(n)`；字符串结果可用。"""
    graph = _install(
        monkeypatch,
        _FakeGraph(RuntimeError("Unknown property ':ID(PhysicalTable)'"), [["PT1"]]),
    )

    found = falkordb_node_ids("h", 1, "g", {"PhysicalTable": {"PT1"}})

    assert len(graph.native_queries()) == 1
    assert found == {"PhysicalTable": {"PT1"}}


# ---------------------------------------------------------------------------
# 两态返回：None（不可靠，不得当成空集）
# ---------------------------------------------------------------------------


def test_falkordb_node_ids_returns_none_when_native_id_is_numeric(monkeypatch):
    """`id(n)` 给数字内部 id → None（拿数字比 node_id 会把全部端点误判为缺失）。"""
    graph = _install(monkeypatch, _FakeGraph([], [[1001]]))

    assert falkordb_node_ids("h", 1, "g", {"PhysicalTable": {"PT1", "PT2"}}) is None
    assert len(graph.native_queries()) == 1


def test_falkordb_node_ids_returns_none_when_property_probe_returns_numbers(
    monkeypatch,
):
    """属性探测本身给数字（口径异常）→ 转 `id(n)`；`id(n)` 空 → None。"""
    _install(monkeypatch, _FakeGraph([[1001]], []))

    assert falkordb_node_ids("h", 1, "g", {"PhysicalTable": {"PT1"}}) is None


def test_falkordb_node_ids_returns_none_when_both_probes_fail(monkeypatch):
    """两条探测都异常 → None（不是空集：说「全缺失」会误导）。"""
    graph = _install(
        monkeypatch,
        _FakeGraph(RuntimeError("no property"), RuntimeError("no id(n)")),
    )

    assert falkordb_node_ids("h", 1, "g", {"PhysicalTable": {"PT1"}}) is None
    assert len(graph.native_queries()) == 1


def test_falkordb_node_ids_returns_none_if_any_label_unreliable(monkeypatch):
    """任一标签探测不可靠 → 整体 None（部分标签的结论不足以校验整批端点）。"""
    _install(monkeypatch, _FakeGraph([["PT1"]], [[7]]))

    found = falkordb_node_ids("h", 1, "g", {"PhysicalTable": {"PT1"}, "Col": {"CO1"}})

    assert found is None


# ---------------------------------------------------------------------------
# 端点门两分支：无法校验 / 端点缺失
# ---------------------------------------------------------------------------


def test_falkordb_endpoint_gate_reports_unverifiable_when_node_ids_none(
    tmp_path, monkeypatch, capsys
):
    """探测不可靠 → 「无法可靠校验」独立报错，措辞不同于「端点缺失」。"""
    _write_rel_csv(tmp_path, "PT1", "PT2")
    _install(monkeypatch, _FakeGraph(RuntimeError("no property"), [[7]]))

    allowed = graph_ops._check_only_endpoints(
        tmp_path, ["RELATES_TO"], "falkordb", _GRAPH_CONFIG
    )

    assert allowed is False
    err = capsys.readouterr().err
    assert "无法在现图中可靠校验端点 node_id" in err
    assert "FalkorDB 节点 ID 口径不匹配或图不可查" in err
    assert ":ID(<Label>)" in err
    assert "图未做任何改动" in err
    # 不得伪装成「端点缺失」（那是另一分支的结论）
    assert "个端点 node_id 在现图中不存在" not in err


def test_falkordb_endpoint_gate_aborts_before_graph_write_when_unverifiable(
    tmp_path, monkeypatch, capsys
):
    """门在写图前中止：`_update_graph` 返回 False、loader 零调用、无 graph_state 回填。"""
    _write_rel_csv(tmp_path, "PT1", "PT2")
    _install(monkeypatch, _FakeGraph([], []))
    monkeypatch.setattr(
        graph_ops,
        "ConfigManager",
        lambda: _StubConfigManager({"graph": {"backend": "falkordb", **_GRAPH_CONFIG}}),
    )
    writes: list[Path] = []

    def _spy_upsert(*args, **kwargs):
        writes.append(Path(args[0]))

    monkeypatch.setattr(graph_ops, "upsert_csv_to_falkordb", _spy_upsert)

    report_state: dict = {}
    ok = graph_ops._update_graph(
        tmp_path, "update", only=["RELATES_TO"], report_state=report_state
    )

    assert ok is False
    assert writes == []
    assert report_state == {}
    assert "无法在现图中可靠校验端点 node_id" in capsys.readouterr().err


def test_falkordb_endpoint_gate_still_reports_missing_endpoints(
    tmp_path, monkeypatch, capsys
):
    """探测可靠（属性命中 PT1）→ 仍走既有「端点缺失」分支（PT2 缺失 + 先跑全量指引）。"""
    _write_rel_csv(tmp_path, "PT1", "PT2")
    _install(monkeypatch, _FakeGraph([["PT1"]]))

    allowed = graph_ops._check_only_endpoints(
        tmp_path, ["RELATES_TO"], "falkordb", _GRAPH_CONFIG
    )

    assert allowed is False
    err = capsys.readouterr().err
    assert "1 个端点 node_id 在现图中不存在" in err
    assert "PhysicalTable: PT2" in err
    assert "请先不带 --only 跑一次全量 meta graph" in err
    assert "无法在现图中可靠校验" not in err


def test_falkordb_endpoint_gate_passes_when_all_endpoints_present(
    tmp_path, monkeypatch
):
    """两端点都在现图（属性命中）→ 门放行。"""
    _write_rel_csv(tmp_path, "PT1", "PT2")
    _install(monkeypatch, _FakeGraph([["PT1"], ["PT2"]]))

    allowed = graph_ops._check_only_endpoints(
        tmp_path, ["RELATES_TO"], "falkordb", _GRAPH_CONFIG
    )

    assert allowed is True
