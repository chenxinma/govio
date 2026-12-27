"""`meta graph --only` 边表增量 + 校验报告口径（round11 Q2）。

固定四件事：

1. `--only RELATES_TO` 只动 RELATES_TO 边，其余节点/边类型计数不变、assets 不重生成
2. 报告口径诚实化：`applied` 只含所选实体、`graph_state` 给全量实测计数、
   `changes` 只订阅所选实体（未选中实体的会话增量留给下一次完整报告）
3. 幂等重跑：applied 仍 >0、changes 全 skipped、graph_state 不变
4. 端点缺失（owner 2026-12-26 裁决）：硬报错 + 图零改动 + 退出码 1
   （CURRENT 指针 / 实测计数 / 报告字节 / 代文件清单全不变，门早于 materialize_new_gen）；
   `--only` 与 rebuild/clear 互斥、未知实体报可用清单
5. 未选中实体的新增行不入图（`only_entities` 真收窄，去掉过滤则用例必红）

后端夹具为真实 ladybug（copy-on-write 代际）与 `--mode` 三取值的 CLI 校验。
"""

import argparse
import json
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from govio.cli.meta import cmd_graph, step_meta_export, step_rel_export
from govio.cli.meta import commands as meta_commands
from govio.cli.meta import graph_ops as meta_graph_ops
from govio.graph.graph_state import ladybug_graph_state


class StubConfigManager:
    """打桩 ConfigManager：返回指定配置（不读 ~/.govio/config.yaml）"""

    def __init__(self, config: dict):
        self._config = config

    def exists(self) -> bool:
        return True

    def load(self) -> dict:
        return self._config


# ---------------------------------------------------------------------------
# 夹具
# ---------------------------------------------------------------------------


@pytest.fixture
def duck_db(tmp_path):
    """三张表的 DuckDB 文件（三条互不重复的 RELATES_TO 端点对）。"""
    db_path = str(tmp_path / "t.duckdb")
    conn = duckdb.connect(db_path)
    conn.execute("CREATE TABLE a (x INTEGER, y VARCHAR)")
    conn.execute("CREATE TABLE b (x INTEGER)")
    conn.execute("CREATE TABLE c (x INTEGER)")
    conn.close()
    return db_path


@pytest.fixture
def rel_file(tmp_path):
    """3 条关系：a->b、b->c、a->c（RELATES_TO diff_key=(source,target) 各不同）。"""
    data = {
        "version": "1.0",
        "relationships": [
            {
                "source": {"PhysicalTable": "local.main.a", "Cols": ["x"]},
                "target": {"PhysicalTable": "local.main.b", "Cols": ["x"]},
                "relationship_type": "many_to_one",
                "description": "a.x 引用 b.x",
            },
            {
                "source": {"PhysicalTable": "local.main.b", "Cols": ["x"]},
                "target": {"PhysicalTable": "local.main.c", "Cols": ["x"]},
                "relationship_type": "many_to_one",
                "description": "b.x 引用 c.x",
            },
            {
                "source": {"PhysicalTable": "local.main.a", "Cols": ["y"]},
                "target": {"PhysicalTable": "local.main.c", "Cols": ["x"]},
                "relationship_type": "many_to_one",
                "description": "a.y 引用 c.x",
            },
        ],
    }
    path = tmp_path / "relationships.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return str(path)


def _stub_config(monkeypatch, tmp_path, graph_config: dict | None = None):
    """打桩图配置，返回 (CSV 目录, assets 目录)。

    assets 目录须预先存在：代际文件/指针落盘不自建父目录（既有行为）。
    """
    out = tmp_path / "out"
    assets = tmp_path / "assets"
    assets.mkdir(exist_ok=True)
    config = {
        "graph": graph_config
        if graph_config is not None
        else {
            "backend": "ladybug",
            "ladybug": {"db_path": str(assets / "ontology.lbdb")},
        }
    }

    def _stub_config_manager():
        return StubConfigManager(config)

    monkeypatch.setattr(meta_graph_ops, "ConfigManager", _stub_config_manager)
    monkeypatch.setattr(meta_commands, "ConfigManager", _stub_config_manager)
    return out, assets


def _graph_args(
    out: Path, assets: Path, *, mode: str = "update", only: list[str] | None = None
) -> argparse.Namespace:
    return argparse.Namespace(
        output=str(out), mode=mode, assets_dir=str(assets), report=None, only=only
    )


def _read_report(out: Path) -> dict:
    return json.loads((out / "import-report.json").read_text(encoding="utf-8"))


def _import_nodes(out: Path, duck_db, assets: Path) -> None:
    """导出节点/列（不含关系）并全量入图。"""
    result = step_meta_export(
        out, source="duckdb", db_path=duck_db, schemas=["main"], datasource_name="local"
    )
    assert result is not None
    cmd_graph(_graph_args(out, assets))


def _current_pointer(assets: Path) -> str:
    return (assets / "ontology.lbdb.CURRENT").read_text(encoding="utf-8").strip()


def _assets_md_snapshot(assets: Path) -> dict[str, bytes]:
    """assets 产物（*.md）逐字节快照：用于证明 `--only` 没重生成 assets。"""
    return {
        str(p.relative_to(assets)): p.read_bytes() for p in sorted(assets.rglob("*.md"))
    }


# ---------------------------------------------------------------------------
# ① --only 只刷所选边，其余实体计数不变、assets 不重生成
# ---------------------------------------------------------------------------


def test_only_relates_to_writes_edges_and_leaves_others_untouched(
    duck_db, rel_file, tmp_path, monkeypatch, capsys
):
    out, assets = _stub_config(monkeypatch, tmp_path)
    _import_nodes(out, duck_db, assets)
    before = _read_report(out)["graph_state"]
    before_assets = _assets_md_snapshot(assets)
    assert before_assets  # 全量跑过的 assets 已在，用于对比“没重生成”
    capsys.readouterr()

    assert step_rel_export(out, rel_file)
    cmd_graph(_graph_args(out, assets, only=["RELATES_TO"]))
    report = _read_report(out)
    after = report["graph_state"]

    # 边 0 -> 3，其余节点/边类型计数逐一不变
    assert before["available"] is True and after["available"] is True
    assert before["edges"]["RELATES_TO"] == 0
    assert after["edges"]["RELATES_TO"] == 3
    assert after["nodes"] == before["nodes"]
    assert {k: v for k, v in after["edges"].items() if k != "RELATES_TO"} == {
        k: v for k, v in before["edges"].items() if k != "RELATES_TO"
    }

    # applied 只含所选实体；changes 只订阅所选实体（本轮 added 3）
    assert report["applied"] == {
        "mode": "update",
        "nodes": {},
        "edges": {"RELATES_TO": 3},
        "totals": 3,
    }
    assert report["summary"]["applied_totals"] == 3
    assert set(report["changes"]["edges"]) == {"RELATES_TO"}
    assert report["changes"]["nodes"] == {}
    assert report["changes"]["totals"]["added"] == 3

    # 部分刷写不重生成 assets（产物逐字节不变），并给出明确提示
    assert _assets_md_snapshot(assets) == before_assets
    assert "--only 只刷新所选实体，未重新生成 assets" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# ③ 幂等重跑：applied 3 / changes skipped 3 / graph_state 不变
# ---------------------------------------------------------------------------


def test_only_relates_to_rerun_is_idempotent(duck_db, rel_file, tmp_path, monkeypatch):
    out, assets = _stub_config(monkeypatch, tmp_path)
    _import_nodes(out, duck_db, assets)

    step_rel_export(out, rel_file)
    cmd_graph(_graph_args(out, assets, only=["RELATES_TO"]))
    first = _read_report(out)

    step_rel_export(out, rel_file)
    cmd_graph(_graph_args(out, assets, only=["RELATES_TO"]))
    second = _read_report(out)

    assert second["applied"] == {
        "mode": "update",
        "nodes": {},
        "edges": {"RELATES_TO": 3},
        "totals": 3,
    }
    # 仓储视角：本轮键值全同 → skipped（不等于「没写图」，见 applied）
    assert second["changes"]["totals"] == {
        "added": 0,
        "updated": 0,
        "skipped": 3,
        "deleted": 0,
    }
    assert second["graph_state"]["nodes"] == first["graph_state"]["nodes"]
    assert second["graph_state"]["edges"] == first["graph_state"]["edges"]


# ---------------------------------------------------------------------------
# ④ 端点缺失负例：报错 + 图零改动 + 退出码 1
# ---------------------------------------------------------------------------


def test_only_missing_endpoint_errors_before_any_graph_write(
    duck_db, tmp_path, monkeypatch, capsys
):
    out, assets = _stub_config(monkeypatch, tmp_path)
    _import_nodes(out, duck_db, assets)
    before_state = _read_report(out)["graph_state"]
    before_pointer = _current_pointer(assets)
    before_gens = sorted(p.name for p in assets.glob("ontology.lbdb.gen*"))
    before_report = (out / "import-report.json").read_text(encoding="utf-8")
    node_id = pd.read_csv(out / "PhysicalTable.csv", dtype=str)[":ID(PhysicalTable)"][0]
    capsys.readouterr()

    # 手工写一条端点不存在的边 CSV（绕过 rel 步骤的表引用校验，直测图侧门）
    pd.DataFrame(
        {
            ":START_ID(PhysicalTable)": [node_id],
            ":END_ID(PhysicalTable)": ["PT404404"],
        }
    ).to_csv(out / "RELATES_TO.csv", index=False)

    with pytest.raises(SystemExit) as exc:
        cmd_graph(_graph_args(out, assets, only=["RELATES_TO"]))

    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "--only 端点校验失败" in err
    assert "PT404404" in err
    assert "先不带 --only 跑一次全量" in err

    # 图零改动：CURRENT 指针未切换、实测计数不变；报告不落半截
    assert _current_pointer(assets) == before_pointer
    assert (
        ladybug_graph_state(str(assets / "ontology.lbdb"))["edges"]["RELATES_TO"] == 0
    )
    assert _read_report(out)["graph_state"] == before_state
    assert (out / "import-report.json").read_text(encoding="utf-8") == before_report
    # 代文件清单前后完全不变：门若搜到 materialize_new_gen 之后，会留下未切换的垃圾代文件
    assert sorted(p.name for p in assets.glob("ontology.lbdb.gen*")) == before_gens


# ---------------------------------------------------------------------------
# R3：--only 取值与互斥（CLI 级校验，失败退出码 1）
# ---------------------------------------------------------------------------


def test_only_requires_update_mode(tmp_path, monkeypatch, capsys):
    out, assets = _stub_config(monkeypatch, tmp_path)
    out.mkdir()
    for mode in ("rebuild", "clear"):
        with pytest.raises(SystemExit) as exc:
            cmd_graph(_graph_args(out, assets, mode=mode, only=["RELATES_TO"]))
        assert exc.value.code == 1
        assert f"--only 与 --mode {mode} 互斥" in capsys.readouterr().err


def test_only_unknown_entity_lists_available(tmp_path, monkeypatch, capsys):
    out, assets = _stub_config(monkeypatch, tmp_path)
    out.mkdir()
    with pytest.raises(SystemExit) as exc:
        cmd_graph(_graph_args(out, assets, only=["RELATES_TO,NOPE"]))
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "未知实体: NOPE" in err
    assert "RELATES_TO" in err and "HAS_COLUMN" in err


def test_only_repeated_flags_accumulate(tmp_path, monkeypatch):
    from govio.cli.meta.commands import _only_entities

    assert _only_entities(["RELATES_TO", "HAS_COLUMN,OWNS"], "update") == [
        "RELATES_TO",
        "HAS_COLUMN",
        "OWNS",
    ]
    assert _only_entities(["RELATES_TO,RELATES_TO"], "update") == ["RELATES_TO"]
    assert _only_entities(None, "update") is None


# ---------------------------------------------------------------------------
# backend=none：applied 整段 null + reason；端点校验回退 output CSV
# ---------------------------------------------------------------------------


def test_only_without_backend_nulls_applied_and_reports_reason(
    duck_db, rel_file, tmp_path, monkeypatch
):
    out, assets = _stub_config(monkeypatch, tmp_path, graph_config={})
    _import_nodes(out, duck_db, assets)
    step_rel_export(out, rel_file)

    cmd_graph(_graph_args(out, assets, only=["RELATES_TO"]))
    report = _read_report(out)

    assert report["backend"] == "none"
    assert report["applied"] is None
    assert "未配置 graph backend" in report["applied_reason"]
    assert report["summary"]["applied_totals"] is None
    assert report["graph_state"]["available"] is False
    assert "未配置 graph backend" in report["graph_state"]["reason"]


def test_only_without_backend_checks_endpoints_against_csv(
    tmp_path, monkeypatch, capsys
):
    """backend=none 时端点校验回退 output 目录节点 CSV（不静默放行）。"""
    out, assets = _stub_config(monkeypatch, tmp_path, graph_config={})
    out.mkdir()
    pd.DataFrame(
        {
            ":ID(PhysicalTable)": ["PT_A"],
            "full_table_name": ["local.main.a"],
            "name": ["A"],
        }
    ).to_csv(out / "PhysicalTable.csv", index=False)
    pd.DataFrame(
        {
            ":START_ID(PhysicalTable)": ["PT_A"],
            ":END_ID(PhysicalTable)": ["PT_MISSING"],
        }
    ).to_csv(out / "RELATES_TO.csv", index=False)

    with pytest.raises(SystemExit) as exc:
        cmd_graph(_graph_args(out, assets, only=["RELATES_TO"]))

    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "CSV 目录中不存在" in err
    assert "PT_MISSING" in err


# ---------------------------------------------------------------------------
# 不带 --only：全量路径照旧（assets 照常生成、applied 全量、graph_state 有计数）
# ---------------------------------------------------------------------------


def test_full_run_keeps_assets_and_reports_full_applied(
    duck_db, rel_file, tmp_path, monkeypatch, capsys
):
    out, assets = _stub_config(monkeypatch, tmp_path)
    _import_nodes(out, duck_db, assets)
    step_rel_export(out, rel_file)
    capsys.readouterr()

    cmd_graph(_graph_args(out, assets))
    report = _read_report(out)

    assert (assets / "schema.md").exists()
    assert "--only 只刷新所选实体" not in capsys.readouterr().out
    assert report["applied"]["edges"]["RELATES_TO"] == 3
    assert report["applied"]["totals"] == (
        sum(report["applied"]["nodes"].values())
        + sum(report["applied"]["edges"].values())
    )
    assert report["graph_state"]["available"] is True
    assert report["graph_state"]["edges"]["RELATES_TO"] == 3
    # applied 全量口径与 import_counts 同源
    assert report["applied"]["nodes"] == report["import_counts"]["nodes"]
    assert report["applied"]["edges"] == report["import_counts"]["edges"]


# ---------------------------------------------------------------------------
# 未选中实体的新增行不入图（only_entities 收窄的 discriminating 用例）
# ---------------------------------------------------------------------------


def test_only_skips_new_rows_of_unselected_entities(
    duck_db, rel_file, tmp_path, monkeypatch
):
    """未选中的 Col.csv 追加一条真新行：`--only RELATES_TO` 后 Col 计数不增、applied 不含 Col。

    discriminating：去掉 loader 的 `only_entities` 过滤后这条新行会被写进图，
    `graph_state.nodes.Col` 变为 +1，本用例必红。
    """
    out, assets = _stub_config(monkeypatch, tmp_path)
    _import_nodes(out, duck_db, assets)
    step_rel_export(out, rel_file)
    cmd_graph(_graph_args(out, assets, only=["RELATES_TO"]))
    before = _read_report(out)["graph_state"]

    # 夹具前提：图里的 Col 计数等于 Col.csv 行数，追加后 CSV 多一行
    col_csv = out / "Col.csv"
    df = pd.read_csv(col_csv, dtype=str)
    assert before["nodes"]["Col"] == len(df)
    new_row = dict.fromkeys(df.columns, "")
    new_row[":ID(Col)"] = "COQ2NEWROW"
    new_row["column"] = "q2_new_column"
    new_row["name"] = "q2_new_column"
    pd.concat([df, pd.DataFrame([new_row])], ignore_index=True).to_csv(
        col_csv, index=False
    )

    cmd_graph(_graph_args(out, assets, only=["RELATES_TO"]))
    report = _read_report(out)

    # 新行没入图（未选中实体不读不写），applied 也不含未选中实体
    assert report["graph_state"]["nodes"]["Col"] == before["nodes"]["Col"]
    assert "Col" not in report["applied"]["nodes"]
    assert report["applied"]["edges"] == {"RELATES_TO": 3}


# ---------------------------------------------------------------------------
# applied 取数源是本轮 --output 目录，不是持久化仓储快照（评审 P1 必修）
# ---------------------------------------------------------------------------


def test_applied_counts_output_dir_not_repository_snapshot(
    duck_db, rel_file, tmp_path, monkeypatch
):
    """dirA 全量（仓储与图都含 dirA 全部实体）后，dirB 只放 RELATES_TO.csv：

    `meta graph --output dirB` 的 applied 只含 dirB 实际读到的实体，不再把仓储
    里 dirA 的节点算进来（端点已在现图，端点门通过）。
    """
    out_a, assets = _stub_config(monkeypatch, tmp_path)
    _import_nodes(out_a, duck_db, assets)
    step_rel_export(out_a, rel_file)
    cmd_graph(_graph_args(out_a, assets))
    report_a = _read_report(out_a)
    dir_a_nodes = dict(report_a["applied"]["nodes"])
    assert dir_a_nodes["PhysicalTable"] == 3
    assert dir_a_nodes["Col"] == 4

    out_b = tmp_path / "out_b"
    out_b.mkdir()
    (out_b / "RELATES_TO.csv").write_bytes((out_a / "RELATES_TO.csv").read_bytes())

    cmd_graph(_graph_args(out_b, assets))
    report_b = _read_report(out_b)

    assert report_b["applied"] == {
        "mode": "update",
        "nodes": {},
        "edges": {"RELATES_TO": 3},
        "totals": 3,
    }
    assert report_b["summary"]["applied_totals"] == 3
    # import_counts 取数源不变（仓储快照，仍含 dirA 的实体）——本轮不动其既有语义
    assert report_b["import_counts"]["nodes"]["PhysicalTable"] == 3

    # 正例不回归：共享仓储 + 同目录（dirA 再跑一次），applied 与 CSV 现状一致
    cmd_graph(_graph_args(out_a, assets))
    report_a2 = _read_report(out_a)
    assert report_a2["applied"]["nodes"] == dir_a_nodes
    assert report_a2["applied"]["nodes"] == report_a2["import_counts"]["nodes"]
