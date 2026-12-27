"""FalkorDB 真机 e2e（round11 Q2 增补）：节点 ID 口径、graph_state 计数与 `--only` 端点门。

默认跳过；设置 ``GOVIO_REAL_FALKORDB=1`` 后执行（与 ``tests/test_real_dbtest.py`` 同风格）。
用例不自起容器：连本地已有的 FalkorDB 服务，连接信息走
``GOVIO_FALKORDB_HOST``（默认 localhost）/ ``GOVIO_FALKORDB_PORT``（默认 16379，避开本机
6379 常用端口），图名独立为 ``govio_q2_it``，用例自行 ensure 清理（前后各
``delete_falkordb_graph``），不碰既有 ``ontology`` 图。

起服务（wslc，用完 stop + remove）：

    wslc run -d --name govio-falkordb-q2 -p 16379:6379 \\
        m.daocloud.io/docker.io/falkordb/falkordb:latest
    wslc exec govio-falkordb-q2 redis-cli ping   # PONG 后即可跑本文件
    GOVIO_REAL_FALKORDB=1 uv run --no-sync -m pytest tests/test_real_falkordb.py -q

锁住三条真机事实（原先文档口径与实测相反，见 docs/specs/graph.md）：

1. bulk（``--mode rebuild``）导入后 `` n.`:ID(<Label>)` `` **是节点属性**且值即 10 字符
   node_id；``id(n)`` 是引擎内部**数字** id（不是 node_id）。
2. ``graph_state`` 在 FalkorDB 上 ``available: true``，6 节点 9 边计数与 ladybug 同口径。
3. ``--only RELATES_TO`` 端点门能放行真实端点；端点被篡改 → 硬报错退 1 且图内计数不变
   （零写入）。
"""

import argparse
import json
import os
from pathlib import Path

import duckdb
import pandas as pd
import pytest
from falkordb import FalkorDB

from govio.cli.config import ConfigManager
from govio.cli.meta import cmd_graph, step_meta_export, step_rel_export
from govio.graph.falkordb_loader import delete_falkordb_graph
from govio.graph.graph_state import falkordb_graph_state

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.getenv("GOVIO_REAL_FALKORDB") != "1",
        reason="GOVIO_REAL_FALKORDB=1 才执行真实 FalkorDB 集成测试",
    ),
]

_HOST = os.getenv("GOVIO_FALKORDB_HOST", "localhost")
_PORT = int(os.getenv("GOVIO_FALKORDB_PORT", "16379"))
_GRAPH = "govio_q2_it"

# 4 张表 / 17 列（5+4+4+4）→ PhysicalTable 4、Col 17、HAS_COLUMN 17、OWNS 4
_TABLES = {
    "orders": ["id", "customer_id", "amount", "status", "created_at"],
    "customers": ["id", "name", "region", "signup_at"],
    "products": ["id", "name", "price", "category"],
    "line_items": ["id", "order_id", "product_id", "quantity"],
}
_RELATIONSHIPS = [
    ("orders", "customer_id", "customers", "id"),
    ("line_items", "order_id", "orders", "id"),
    ("line_items", "product_id", "products", "id"),
]

# F3 实测值：6 节点 9 边（graphmodel 声明全集，缺失类型计 0）
_EXPECTED_NODES = {
    "Datasource": 1,
    "PhysicalTable": 4,
    "Col": 17,
    "Standard": 0,
    "Metric": 0,
    "Dimension": 0,
}
_EXPECTED_EDGES = {
    "HAS_COLUMN": 17,
    "OWNS": 4,
    "COMPLIES_WITH": 0,
    "RELATES_TO": 3,
    "USES_TABLE": 0,
    "REFERS_COLUMN": 0,
    "DERIVED_FROM": 0,
    "DIMENSION_USED": 0,
    "SUPERSEDES": 0,
}


def _graph_settings() -> dict:
    return {"host": _HOST, "port": _PORT, "graph": _GRAPH}


def _graph_args(
    output: Path, assets: Path, *, mode: str = "update", only: list[str] | None = None
) -> argparse.Namespace:
    return argparse.Namespace(
        output=str(output), mode=mode, assets_dir=str(assets), report=None, only=only
    )


def _assert_service_reachable() -> None:
    """GOVIO_REAL_FALKORDB=1 已声明有服务：连不上就失败（不静默 skip）。"""
    try:
        FalkorDB(host=_HOST, port=_PORT).execute_command("PING")
    except Exception as exc:
        pytest.fail(
            f"FalkorDB 服务不可达（{_HOST}:{_PORT}）：{exc}。请先起容器："
            "wslc run -d --name govio-falkordb-q2 -p 16379:6379 "
            "m.daocloud.io/docker.io/falkordb/falkordb:latest"
        )


def _build_duckdb(path: Path) -> Path:
    conn = duckdb.connect(str(path))
    try:
        for table, columns in _TABLES.items():
            cols = ", ".join(f"{name} VARCHAR" for name in columns)
            conn.execute(f"CREATE TABLE {table} ({cols})")
    finally:
        conn.close()
    return path


def _write_relationships(path: Path) -> Path:
    payload = {
        "version": "1.0",
        "relationships": [
            {
                "source": {"PhysicalTable": f"local.main.{src}", "Cols": [src_col]},
                "target": {"PhysicalTable": f"local.main.{dst}", "Cols": [dst_col]},
                "relationship_type": "many_to_one",
                "description": f"{src}.{src_col} -> {dst}.{dst_col}",
            }
            for src, src_col, dst, dst_col in _RELATIONSHIPS
        ],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def _relates_to_count() -> int:
    state = falkordb_graph_state(_HOST, _PORT, _GRAPH)
    assert state["available"] is True, state["reason"]
    return state["edges"]["RELATES_TO"]


@pytest.fixture(scope="module")
def real_graph(tmp_path_factory):
    """真实图后端环境：隔离 HOME（真实 ConfigManager）→ 4 表/17 列/3 边全量 rebuild。"""
    _assert_service_reachable()
    mp = pytest.MonkeyPatch()
    home = tmp_path_factory.mktemp("q2-falkordb-home")
    mp.setenv("HOME", str(home))
    mp.setenv("USERPROFILE", str(home))
    # 隔离的 HOME 下写真实 config.yaml（不 stub ConfigManager，走 CLI 同款配置加载路径）
    ConfigManager().save(
        {"graph": {"backend": "falkordb", "falkordb": _graph_settings()}}
    )

    out = home / "output"
    assets = home / "assets"
    assets.mkdir()
    db_path = _build_duckdb(home / "meta.duckdb")
    rel_file = _write_relationships(home / "relationships.json")

    # 幂等：清掉上次异常退出可能留下的同名图
    delete_falkordb_graph(_HOST, _PORT, _GRAPH)
    try:
        assert step_meta_export(
            out,
            source="duckdb",
            db_path=str(db_path),
            schemas=["main"],
            datasource_name="local",
        )
        assert step_rel_export(out, str(rel_file))
        cmd_graph(_graph_args(out, assets, mode="rebuild"))
        yield {"home": home, "out": out, "assets": assets}
    finally:
        delete_falkordb_graph(_HOST, _PORT, _GRAPH)
        mp.undo()


# ---------------------------------------------------------------------------
# F3：rebuild 后 graph_state 实测计数（6 节点 9 边具体值）
# ---------------------------------------------------------------------------


def test_rebuild_graph_state_reports_real_counts(real_graph):
    state = falkordb_graph_state(_HOST, _PORT, _GRAPH)

    assert state["available"] is True, state["reason"]
    assert state["nodes"] == _EXPECTED_NODES
    assert state["edges"] == _EXPECTED_EDGES


# ---------------------------------------------------------------------------
# F1：bulk 导入后 `:ID(<Label>)` 是节点属性（值即 node_id），id(n) 是数字内部 id
# ---------------------------------------------------------------------------


def test_id_property_is_real_node_id_after_bulk_load(real_graph):
    graph = FalkorDB(host=_HOST, port=_PORT).select_graph(_GRAPH)
    csv_ids = {
        str(v).strip()
        for v in pd.read_csv(real_graph["out"] / "PhysicalTable.csv", dtype=str)[
            ":ID(PhysicalTable)"
        ]
    }

    prop_rows = graph.query(
        "MATCH (n:PhysicalTable) RETURN n.`:ID(PhysicalTable)`"
    ).result_set
    prop_values = [row[0] for row in prop_rows]

    # 属性真实存在、全是字符串 node_id，且与 CSV 的 :ID 集合一致
    assert len(prop_values) == 4
    assert all(isinstance(v, str) and v for v in prop_values)
    assert set(prop_values) == csv_ids

    # 对照组锁住 F2 的前提：id(n) 是数字内部 id，与 node_id 完全不同口径
    native_values = [
        row[0] for row in graph.query("MATCH (n:PhysicalTable) RETURN id(n)").result_set
    ]
    assert native_values
    assert all(isinstance(v, int) for v in native_values)


# ---------------------------------------------------------------------------
# F3：`--only RELATES_TO` 端点门通过（端点经属性口径真认得出）
# ---------------------------------------------------------------------------


def test_only_relates_to_passes_endpoint_gate(real_graph, capsys):
    out = real_graph["out"]
    assets = real_graph["assets"]
    capsys.readouterr()

    cmd_graph(_graph_args(out, assets, only=["RELATES_TO"]))

    captured = capsys.readouterr()
    assert "--only 端点校验失败" not in captured.err
    assert "RELATES_TO" in captured.out
    assert _relates_to_count() == 3


# ---------------------------------------------------------------------------
# F3：端点篡改 → 硬报错退 1、图内计数不变（零写入）
# ---------------------------------------------------------------------------


def test_tampered_endpoint_is_rejected_without_writing(real_graph, tmp_path, capsys):
    out = real_graph["out"]
    assets = real_graph["assets"]
    bad_dir = tmp_path / "out_bad"
    bad_dir.mkdir()
    edges = pd.read_csv(out / "RELATES_TO.csv", dtype=str)
    edges.iloc[0, edges.columns.get_loc(":END_ID(PhysicalTable)")] = "PTdeadbeef"
    edges.to_csv(bad_dir / "RELATES_TO.csv", index=False)
    before_report = (out / "import-report.json").read_bytes()
    before_count = _relates_to_count()
    capsys.readouterr()

    with pytest.raises(SystemExit) as exc:
        cmd_graph(_graph_args(bad_dir, assets, only=["RELATES_TO"]))

    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "1 个端点 node_id 在现图中不存在" in err
    assert "PhysicalTable: PTdeadbeef" in err
    assert "图未做任何改动" in err
    # 两个分支不得串台：这是「确实缺失」，不是「口径不匹配/无法校验」
    assert "无法在现图中可靠校验" not in err

    # 零写入：图内 RELATES_TO 仍 3 条，失败目录不落报告，原报告逐字节不变
    assert _relates_to_count() == before_count == 3
    assert not (bad_dir / "import-report.json").exists()
    assert (out / "import-report.json").read_bytes() == before_report
