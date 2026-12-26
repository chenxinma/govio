"""`govio.graph.graph_state` 的 FalkorDB 端点存在性探测（两段口径）。

FalkorDB 的 node_id 落地口径存疑（docs/specs/graph.md）：upsert 路径按属性
`` `:ID(<Label>)` `` 写入，bulk 路径的 `` `:ID(...)` `` 不落为属性（metadata/caliber.py
口径）。故实现先查属性，查询异常或返回空集时回退 `id(n)`（原生节点 id），两条都
拿不到则返回空集、端点门按「缺失」退 1（安全侧）。

本机无 FalkorDB 服务，这里用假客户端钉住两段探测与回退路径确实被执行到；
真机 e2e 需在有服务的环境补。
"""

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


def _install(monkeypatch, graph: _FakeGraph) -> _FakeGraph:
    monkeypatch.setattr(
        graph_state_module, "FalkorDB", lambda host=None, port=None: _FakeClient(graph)
    )
    return graph


def test_falkordb_node_ids_uses_id_property_when_present(monkeypatch):
    """属性 `` `:ID(<Label>)` `` 命中时直接用属性结果，不回退 `id(n)`。"""
    graph = _install(monkeypatch, _FakeGraph([["PT1"]]))

    found = falkordb_node_ids("h", 1, "g", {"PhysicalTable": {"PT1", "PT2"}})

    assert found == {"PhysicalTable": {"PT1"}}
    assert ":ID(PhysicalTable)" in graph.queries[0]
    assert graph.native_queries() == []


def test_falkordb_node_ids_falls_back_to_native_id_when_property_empty(monkeypatch):
    """属性查询返回空集（bulk 导入后属性不存在）→ 回退 `id(n)` 并返回其结果。"""
    graph = _install(monkeypatch, _FakeGraph([], [[1001]]))

    found = falkordb_node_ids("h", 1, "g", {"PhysicalTable": {"PT1", "PT2"}})

    assert graph.native_queries() == [
        "MATCH (n:PhysicalTable) WHERE id(n) IN $ids RETURN id(n)"
    ]
    assert found == {"PhysicalTable": {"1001"}}


def test_falkordb_node_ids_falls_back_when_property_query_raises(monkeypatch):
    """属性查询异常（属性不存在/语法差异）→ 仍回退 `id(n)`，不让 `--only` 全量误报缺失。"""
    graph = _install(
        monkeypatch,
        _FakeGraph(RuntimeError("Unknown property ':ID(PhysicalTable)'"), [[7]]),
    )

    found = falkordb_node_ids("h", 1, "g", {"PhysicalTable": {"PT1"}})

    assert len(graph.native_queries()) == 1
    assert found == {"PhysicalTable": {"7"}}


def test_falkordb_node_ids_returns_empty_when_both_probes_fail(monkeypatch):
    """两条探测都拿不到 → 空集（不伪造存在，端点门按缺失处理）。"""
    graph = _install(
        monkeypatch,
        _FakeGraph(RuntimeError("no property"), RuntimeError("no id(n)")),
    )

    found = falkordb_node_ids("h", 1, "g", {"PhysicalTable": {"PT1"}})

    assert found == {"PhysicalTable": set()}
    assert len(graph.native_queries()) == 1


def test_falkordb_endpoint_gate_reports_missing_when_both_probes_fail(
    tmp_path, monkeypatch, capsys
):
    """两条探测都失败时端点门按「缺失」硬报错（安全侧：宁可退 1 也不放行写入）。"""
    pd.DataFrame(
        {
            ":START_ID(PhysicalTable)": ["PT1"],
            ":END_ID(PhysicalTable)": ["PT2"],
        }
    ).to_csv(tmp_path / "RELATES_TO.csv", index=False)
    _install(
        monkeypatch,
        _FakeGraph(RuntimeError("no property"), RuntimeError("no id(n)")),
    )

    allowed = graph_ops._check_only_endpoints(
        tmp_path,
        ["RELATES_TO"],
        "falkordb",
        {"falkordb": {"host": "h", "port": 1, "graph": "g"}},
    )

    assert allowed is False
    err = capsys.readouterr().err
    assert "--only 端点校验失败" in err
    assert "2 个端点 node_id" in err
