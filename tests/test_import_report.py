"""import_report 单元测试。

覆盖：
1. classify_rows 的新增/更新/跳过分类（含 NaN 归一；分类逻辑已收编
   `metadata.repository`，此处锁口径不变）
2. 导入计数、三项校验（重复 node_id / 必填缺失 / 孤儿边；帧为数据源）
3. 报告组装与落盘（单次写入，内容契约）
4. 报告口径诚实化（round11 Q2）：`applied`（本次写入行数）/ `graph_state`
   （写图后实测计数）/ backend=none 的 null + reason / 查询失败不抛异常

注：import-delta.json 累计/取走用例随机制退役（round8 A4）删除，等价口径由
`tests/test_repository.py` 的 take_changes / 幂等用例覆盖。
"""

import json

import pandas as pd
import pytest

from govio.graph.graph_state import ladybug_graph_state
from govio.graph.ladybug_loader import import_csv_to_ladybug
from govio.metadata.import_report import (
    APPLIED_REASON_NO_BACKEND,
    GRAPH_STATE_REASON_NOT_QUERIED,
    REPORT_FILE,
    REPORT_VERSION,
    build_import_report,
    collect_applied_counts,
    collect_import_counts,
    run_validation_checks,
    write_import_report,
)
from govio.metadata.repository import MetadataRepository, classify_rows, read_csv_dir

# ---------------------------------------------------------------------------
# classify_rows（收编 metadata.repository，口径锁定）
# ---------------------------------------------------------------------------


def test_classify_rows_fresh_import_counts_all_added(tmp_path):
    df = pd.DataFrame({"key": ["k1", "k2"], "name": ["a", "b"]})
    assert classify_rows(df, None, ["key"]) == {"added": 2, "updated": 0, "skipped": 0}


def test_classify_rows_empty_input_counts_zero():
    assert classify_rows(pd.DataFrame(), pd.DataFrame({"key": ["k1"]}), ["key"]) == {
        "added": 0,
        "updated": 0,
        "skipped": 0,
    }


def test_classify_rows_splits_added_updated_skipped():
    existing = pd.DataFrame({"key": ["k1", "k2", "k3"], "name": ["a", "b", "c"]})
    new = pd.DataFrame({"key": ["k1", "k2", "k4"], "name": ["a", "B", "d"]})
    assert classify_rows(new, existing, ["key"]) == {
        "added": 1,  # k4
        "updated": 1,  # k2 值变化
        "skipped": 1,  # k1 完全相同
    }


def test_classify_rows_treats_nan_and_empty_as_equal():
    existing = pd.DataFrame({"key": ["k1"], "comment": [float("nan")]})
    new = pd.DataFrame({"key": ["k1"], "comment": [""]})
    assert classify_rows(new, existing, ["key"])["skipped"] == 1


def test_classify_rows_missing_key_column_counts_all_added():
    new = pd.DataFrame({"name": ["a", "b"]})
    existing = pd.DataFrame({"key": ["k1"], "name": ["a"]})
    assert classify_rows(new, existing, ["key"])["added"] == 2


# ---------------------------------------------------------------------------
# 导入计数与校验项
# ---------------------------------------------------------------------------


def _write_clean_dir(tmp_path):
    pd.DataFrame(
        {
            ":ID(PhysicalTable)": ["PT1", "PT2"],
            "full_table_name": ["db.s.t1", "db.s.t2"],
            "name": ["T1", "T2"],
        }
    ).to_csv(tmp_path / "PhysicalTable.csv", index=False)
    pd.DataFrame(
        {
            ":ID(Col)": ["CO1"],
            "column": ["db.s.t1.c1"],
            "name": ["C1"],
        }
    ).to_csv(tmp_path / "Col.csv", index=False)
    pd.DataFrame(
        {
            ":START_ID(PhysicalTable)": ["PT1"],
            ":END_ID(Col)": ["CO1"],
        }
    ).to_csv(tmp_path / "HAS_COLUMN.csv", index=False)


def test_collect_import_counts_counts_nodes_and_edges(tmp_path):
    _write_clean_dir(tmp_path)
    counts = collect_import_counts(read_csv_dir(tmp_path))
    assert counts["nodes"] == {"PhysicalTable": 2, "Col": 1}
    assert counts["edges"] == {"HAS_COLUMN": 1}


def test_collect_import_counts_skips_malformed_headers(tmp_path):
    _write_clean_dir(tmp_path)
    pd.DataFrame({"id": ["X1"], "name": ["bad"]}).to_csv(
        tmp_path / "Standard.csv", index=False
    )
    counts = collect_import_counts(read_csv_dir(tmp_path))
    assert "Standard" not in counts["nodes"]


def test_validation_checks_pass_on_clean_dir(tmp_path):
    _write_clean_dir(tmp_path)
    checks = {c["name"]: c for c in run_validation_checks(read_csv_dir(tmp_path))}
    assert all(c["status"] == "pass" for c in checks.values())
    assert checks["orphan_edges"]["count"] == 0


def test_duplicate_node_id_detected(tmp_path):
    _write_clean_dir(tmp_path)
    pd.DataFrame(
        {
            ":ID(PhysicalTable)": ["PT1", "PT1"],
            "full_table_name": ["db.s.t1", "db.s.t1x"],
            "name": ["T1", "T1x"],
        }
    ).to_csv(tmp_path / "PhysicalTable.csv", index=False)
    checks = {c["name"]: c for c in run_validation_checks(read_csv_dir(tmp_path))}
    dup = checks["duplicate_node_ids"]
    assert dup["status"] == "fail"
    assert dup["count"] == 1
    assert any("PT1" in e for e in dup["examples"])


def test_missing_required_detected(tmp_path):
    _write_clean_dir(tmp_path)
    pd.DataFrame(
        {
            ":ID(PhysicalTable)": ["PT1", "PT2"],
            "full_table_name": ["db.s.t1", "db.s.t2"],
            "name": ["", "T2"],
        }
    ).to_csv(tmp_path / "PhysicalTable.csv", index=False)
    pd.DataFrame(
        {
            ":START_ID(PhysicalTable)": ["PT2", ""],
            ":END_ID(Col)": ["CO1", "CO1"],
        }
    ).to_csv(tmp_path / "HAS_COLUMN.csv", index=False)
    checks = {c["name"]: c for c in run_validation_checks(read_csv_dir(tmp_path))}
    missing = checks["missing_required"]
    assert missing["status"] == "fail"
    assert missing["count"] == 2  # 节点缺 name 1 + 边缺端点 1
    assert checks["orphan_edges"]["status"] == "pass"  # 空端点不重复计孤儿
    # 样例文案逐字节锁定（与迁移前口径一致）
    assert missing["examples"] == [
        "PhysicalTable.csv 第2行: name 为空",
        "HAS_COLUMN.csv 第3行: 边端点 ID 为空",
    ]


def test_orphan_edge_detected(tmp_path):
    _write_clean_dir(tmp_path)
    pd.DataFrame(
        {
            ":START_ID(PhysicalTable)": ["PT1"],
            ":END_ID(Col)": ["CO404"],
        }
    ).to_csv(tmp_path / "HAS_COLUMN.csv", index=False)
    checks = {c["name"]: c for c in run_validation_checks(read_csv_dir(tmp_path))}
    orphan = checks["orphan_edges"]
    assert orphan["status"] == "fail"
    assert orphan["count"] == 1
    assert any("CO404" in e for e in orphan["examples"])


# ---------------------------------------------------------------------------
# 报告组装与落盘
# ---------------------------------------------------------------------------


def test_build_import_report_structure_and_summary(tmp_path):
    _write_clean_dir(tmp_path)
    changes = {
        "nodes": {"PhysicalTable": {"added": 2, "updated": 0, "skipped": 0}},
        "edges": {},
        "totals": {"added": 2, "updated": 0, "skipped": 0},
    }
    report = build_import_report(
        read_csv_dir(tmp_path),
        tmp_path,
        mode="update",
        backend="ladybug",
        changes=changes,
    )
    for key in (
        "report_version",
        "generated_at",
        "csv_dir",
        "mode",
        "backend",
        "import_counts",
        "applied",
        "applied_reason",
        "graph_state",
        "changes",
        "checks",
        "summary",
    ):
        assert key in report
    assert report["report_version"] == 2
    assert REPORT_VERSION == 2
    assert report["mode"] == "update"
    assert report["backend"] == "ladybug"
    assert report["import_counts"]["nodes"]["PhysicalTable"] == 2
    assert report["changes"]["totals"] == {"added": 2, "updated": 0, "skipped": 0}
    assert report["summary"]["status"] == "pass"
    assert report["summary"]["checks_failed"] == 0
    assert report["summary"]["changes_totals"] == {
        "added": 2,
        "updated": 0,
        "skipped": 0,
    }
    assert [c["name"] for c in report["checks"]] == [
        "duplicate_node_ids",
        "missing_required",
        "orphan_edges",
    ]
    # applied：缺省由 frames 现算（本次交给 loader 的全部行数）；旧字段 changes 保留
    assert report["applied"] == {
        "mode": "update",
        "nodes": {"PhysicalTable": 2, "Col": 1},
        "edges": {"HAS_COLUMN": 1},
        "totals": 4,
    }
    assert report["applied_reason"] is None
    assert report["summary"]["applied_totals"] == 4
    # graph_state：未传图状态段时明确标为不可查 + 原因，不伪造计数
    assert report["graph_state"] == {
        "available": False,
        "queried_at": None,
        "nodes": None,
        "edges": None,
        "reason": GRAPH_STATE_REASON_NOT_QUERIED,
    }


def test_collect_applied_counts_totals_and_only_filter(tmp_path):
    """applied 口径：帧即 loader 读到的行；`--only` 时只统计所选中实体。"""
    _write_clean_dir(tmp_path)
    frames = read_csv_dir(tmp_path)
    assert collect_applied_counts(frames) == {
        "nodes": {"PhysicalTable": 2, "Col": 1},
        "edges": {"HAS_COLUMN": 1},
        "totals": 4,
    }
    assert collect_applied_counts(frames, ["HAS_COLUMN"]) == {
        "nodes": {},
        "edges": {"HAS_COLUMN": 1},
        "totals": 1,
    }
    # 同一帧，import_counts 仍为全量（--only 不改 CSV 现状口径）
    assert collect_import_counts(frames)["nodes"] == {"PhysicalTable": 2, "Col": 1}


def test_build_import_report_only_narrows_applied(tmp_path):
    _write_clean_dir(tmp_path)
    report = build_import_report(
        read_csv_dir(tmp_path), tmp_path, mode="update", backend="ladybug", only=["Col"]
    )
    assert report["applied"]["nodes"] == {"Col": 1}
    assert report["applied"]["edges"] == {}
    assert report["summary"]["applied_totals"] == 1
    # import_counts 仍为全量（CSV 现状）
    assert report["import_counts"]["nodes"] == {"PhysicalTable": 2, "Col": 1}


def test_build_import_report_backend_none_nulls_applied_with_reason(tmp_path):
    """backend=none（不写图）：applied 整段 null + applied_reason，不报错。"""
    _write_clean_dir(tmp_path)
    report = build_import_report(
        read_csv_dir(tmp_path), tmp_path, mode="update", backend="none"
    )
    assert report["applied"] is None
    assert report["applied_reason"] == APPLIED_REASON_NO_BACKEND
    assert report["summary"]["applied_totals"] is None
    assert report["graph_state"]["available"] is False


def test_build_import_report_uses_given_graph_state(tmp_path):
    """graph_state 由写图方回填（报告组装不自己猜图状态）。"""
    _write_clean_dir(tmp_path)
    state = {
        "available": True,
        "queried_at": "2026-12-26T00:00:00+08:00",
        "nodes": {"PhysicalTable": 2, "Col": 1},
        "edges": {"HAS_COLUMN": 1},
        "reason": None,
    }
    report = build_import_report(
        read_csv_dir(tmp_path),
        tmp_path,
        mode="update",
        backend="ladybug",
        graph_state=state,
    )
    assert report["graph_state"] == state


def test_build_import_report_summary_fail_on_orphan(tmp_path):
    _write_clean_dir(tmp_path)
    pd.DataFrame(
        {
            ":START_ID(PhysicalTable)": ["PT1"],
            ":END_ID(Col)": ["CO404"],
        }
    ).to_csv(tmp_path / "HAS_COLUMN.csv", index=False)
    report = build_import_report(
        read_csv_dir(tmp_path), tmp_path, mode="update", backend="ladybug"
    )
    assert report["summary"]["status"] == "fail"
    assert report["summary"]["checks_failed"] == 1


def test_write_import_report_roundtrip(tmp_path):
    _write_clean_dir(tmp_path)
    report = build_import_report(
        read_csv_dir(tmp_path), tmp_path, mode="update", backend="ladybug"
    )
    path = write_import_report(report, tmp_path / REPORT_FILE)
    assert path.exists()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data == report


def test_write_import_report_failure_keeps_changes(tmp_path, monkeypatch):
    """写报告失败不丢增量计数（PR#29 评审 #2）：peek→写→成功后才清零。"""
    from govio.cli.meta import graph_ops

    df_std = pd.DataFrame([{"node_id": "ST1", "standard_id": "s1", "name": "N"}])
    with MetadataRepository() as repo:
        repo.apply(repo.diff({"Standard": df_std}))
        repo.export_csv(tmp_path)

    real_write = graph_ops.write_import_report

    def _boom(report, path):
        raise OSError("disk full")

    class _NoConfig:
        def load(self):
            return {}

    monkeypatch.setattr(graph_ops, "write_import_report", _boom)
    monkeypatch.setattr(graph_ops, "ConfigManager", _NoConfig)
    with pytest.raises(OSError):
        graph_ops._write_import_report(tmp_path, "update", None)

    with MetadataRepository() as repo:
        assert repo.peek_changes()["totals"]["added"] == 1

    monkeypatch.setattr(graph_ops, "write_import_report", real_write)
    graph_ops._write_import_report(tmp_path, "update", None)
    with MetadataRepository() as repo:
        assert repo.peek_changes()["totals"]["added"] == 0


# ---------------------------------------------------------------------------
# graph_state 实测计数（round11 Q2：三态——有计数 / null / 查询失败置 reason）
# ---------------------------------------------------------------------------


def _build_real_graph(tmp_path):
    """用真实 ladybug 后端建一小张图（PhysicalTable/Col/HAS_COLUMN 各若干）。"""
    _write_clean_dir(tmp_path)
    db_path = tmp_path / "ontology.lbdb"
    import_csv_to_ladybug(tmp_path, db_path)
    return str(db_path)


def test_graph_state_counts_real_ladybug_backend(tmp_path):
    """有后端：按 graphmodel 实体逐类型计数，图中不存在的类型计 0（不报 Binder）。"""
    db_path = _build_real_graph(tmp_path)
    state = ladybug_graph_state(db_path)
    assert state["available"] is True
    assert state["reason"] is None
    assert state["queried_at"]
    assert state["nodes"]["PhysicalTable"] == 2
    assert state["nodes"]["Col"] == 1
    assert state["edges"]["HAS_COLUMN"] == 1
    # 图中完全没有的实体类型计 0（而非缺失键/报错）
    assert state["nodes"]["Standard"] == 0
    assert state["edges"]["RELATES_TO"] == 0


def test_graph_state_unavailable_when_db_missing(tmp_path):
    """查询失败（库文件不存在）：available=false + reason，不抛异常。"""
    state = ladybug_graph_state(str(tmp_path / "missing.lbdb"))
    assert state["available"] is False
    assert state["nodes"] is None and state["edges"] is None
    assert "missing.lbdb" in state["reason"] or "FileNotFoundError" in state["reason"]
