"""MetadataRepository 单元测试（round8 A4）。

覆盖：
1. 分类（classify_rows / row_categories，四分类视图）
2. diff / apply：行序（更新/跳过行移到末尾=merge 同序）、列序、整行覆盖
3. snapshot / export_csv：与 parse_*_csv 同构、导出即逐字节
4. take_changes：增量累计取走清零（import-delta.json 机制的继任者）
5. adopt_csv_dir：目录现状收编（手工/旧产物、仓储丢失重建）
6. 幂等：重复导入第二轮 changes 全 skipped
"""

import json

import pandas as pd

from govio.metadata.repository import (
    ChangeSet,
    EntityChanges,
    MetadataRepository,
    classify_rows,
    row_categories,
)


def _pt_frame(*rows: dict) -> pd.DataFrame:
    return pd.DataFrame(list(rows))


def _col_frame(*rows: dict) -> pd.DataFrame:
    return pd.DataFrame(list(rows))


# ---------------------------------------------------------------------------
# 分类
# ---------------------------------------------------------------------------


def test_classify_rows_keeps_three_key_report_caliber():
    """classify_rows 收编后口径不动：三键计数。"""
    existing = _pt_frame(
        {"full_table_name": "ds.s.a", "name": "A"},
        {"full_table_name": "ds.s.b", "name": "B"},
    )
    new = _pt_frame(
        {"full_table_name": "ds.s.a", "name": "A"},
        {"full_table_name": "ds.s.b", "name": "B2"},
        {"full_table_name": "ds.s.c", "name": "C"},
    )
    counts = classify_rows(new, existing, ["full_table_name"])
    assert counts == {"added": 1, "updated": 1, "skipped": 1}
    assert set(counts) == {"added", "updated", "skipped"}


def test_row_categories_follow_input_order():
    existing = _pt_frame({"full_table_name": "ds.s.b", "name": "B"})
    new = _pt_frame(
        {"full_table_name": "ds.s.c", "name": "C"},
        {"full_table_name": "ds.s.b", "name": "B"},
        {"full_table_name": "ds.s.b", "name": "B2"},
    )
    assert row_categories(new, existing, ["full_table_name"]) == [
        "added",
        "skipped",
        "updated",
    ]


def test_metric_diff_key_consumes_metamodel_declaration():
    """Metric 分类键 = A.3 声明（code + version + effective_from），非业务键 code。"""
    from govio.metadata.repository import classify_key_cols

    assert classify_key_cols("nodes", "Metric") == [
        "code",
        "version",
        "effective_from",
    ]
    assert classify_key_cols("nodes", "PhysicalTable") == ["full_table_name"]
    assert classify_key_cols("edges", "RELATES_TO") == [
        ":START_ID(PhysicalTable)",
        ":END_ID(PhysicalTable)",
        "relationship_type",
    ]
    assert classify_key_cols("edges", "HAS_COLUMN") == [
        ":START_ID(PhysicalTable)",
        ":END_ID(Col)",
    ]


# ---------------------------------------------------------------------------
# diff / apply / snapshot / export
# ---------------------------------------------------------------------------


def test_apply_roundtrip_export_matches_input_bytes(tmp_path):
    """apply -> export_csv：表头 :ID 置首、字符串字节即输入。"""
    repo = MetadataRepository(tmp_path / "meta.sqlite3")
    df = _pt_frame(
        {
            "node_id": "PTAAAAAAAA",
            "full_table_name": "ds.s.a",
            "name": "订单,表",
        }
    )
    repo.apply(repo.diff({"PhysicalTable": df}))
    written = repo.export_csv(tmp_path / "out")

    assert [p.name for p in written] == ["PhysicalTable.csv"]
    text = (tmp_path / "out" / "PhysicalTable.csv").read_text(encoding="utf-8")
    lines = text.splitlines()
    assert lines[0] == ":ID(PhysicalTable),full_table_name,name"
    assert lines[1] == 'PTAAAAAAAA,ds.s.a,"订单,表"'


def test_apply_moves_updated_and_skipped_rows_to_end(tmp_path):
    """行序与 merge 一致：未触碰旧行原序在前，输入行（含 skipped）输入序在后。"""
    repo = MetadataRepository(tmp_path / "meta.sqlite3")
    repo.apply(
        repo.diff(
            {
                "PhysicalTable": _pt_frame(
                    {"node_id": "PTA", "full_table_name": "a", "name": "A"},
                    {"node_id": "PTB", "full_table_name": "b", "name": "B"},
                    {"node_id": "PTC", "full_table_name": "c", "name": "C"},
                )
            }
        )
    )
    repo.apply(
        repo.diff(
            {
                "PhysicalTable": _pt_frame(
                    {"node_id": "PTB", "full_table_name": "b", "name": "B"},
                    {"node_id": "PTC", "full_table_name": "c", "name": "C2"},
                )
            }
        )
    )
    names = repo.snapshot()["PhysicalTable.csv"].df["full_table_name"].tolist()
    assert names == ["a", "b", "c"]


def test_second_round_changes_all_skipped_and_take_clears(tmp_path):
    """幂等：第二轮全 skipped；take_changes 取走即清零。"""
    repo = MetadataRepository(tmp_path / "meta.sqlite3")

    def frame():
        return _pt_frame(
            {"node_id": "PTA", "full_table_name": "a", "name": "A"},
            {"node_id": "PTB", "full_table_name": "b", "name": "B"},
        )

    repo.apply(repo.diff({"PhysicalTable": frame()}))
    first = repo.take_changes()
    assert first["totals"] == {"added": 2, "updated": 0, "skipped": 0}

    repo.apply(repo.diff({"PhysicalTable": frame()}))
    second = repo.take_changes()
    assert second["totals"] == {"added": 0, "updated": 0, "skipped": 2}
    assert second["nodes"]["PhysicalTable"] == {
        "added": 0,
        "updated": 0,
        "skipped": 2,
    }
    assert repo.take_changes()["totals"] == {"added": 0, "updated": 0, "skipped": 0}


def test_report_changes_excludes_deleted_bucket(tmp_path):
    """report_changes 三键口径；deleted 只存在于 ChangeSet 分类。"""
    changes = ChangeSet(
        nodes={
            "PhysicalTable": EntityChanges(
                entity="PhysicalTable",
                rows=_pt_frame({"full_table_name": "a"}),
                categories=("added",),
            )
        },
        edges={},
    )
    report = changes.report_changes()
    assert report["totals"] == {"added": 1, "updated": 0, "skipped": 0}
    assert set(report["nodes"]["PhysicalTable"]) == {"added", "updated", "skipped"}
    assert changes.nodes["PhysicalTable"].deleted.empty


def test_edge_export_filters_all_empty_meta_columns(tmp_path):
    """边导出列序：去重键置首 + 非空元数据列（全空剔除，merge 同口径）。"""
    repo = MetadataRepository(tmp_path / "meta.sqlite3")
    df = pd.DataFrame(
        {
            ":START_ID(Metric)": ["ME1"],
            ":END_ID(Metric)": ["ME2"],
            "change_description": ["口径调整"],
        }
    )
    repo.apply(repo.diff({"SUPERSEDES": df}))
    repo.export_csv(tmp_path / "out")
    header = (
        (tmp_path / "out" / "SUPERSEDES.csv")
        .read_text(encoding="utf-8")
        .splitlines()[0]
    )
    assert header == ":START_ID(Metric),:END_ID(Metric),change_description"


def test_snapshot_is_isomorphic_with_parse_of_export(tmp_path):
    """snapshot 与 parse_*_csv(export 产物) 同构（字符串值、行序）。"""
    from govio.graphmodel import parse_node_csv

    repo = MetadataRepository(tmp_path / "meta.sqlite3")
    df = _pt_frame({"node_id": "PT1", "full_table_name": "a", "name": "A"})
    repo.apply(repo.diff({"PhysicalTable": df}))
    repo.export_csv(tmp_path / "out")

    snap = repo.snapshot()["PhysicalTable.csv"]
    parsed = parse_node_csv(tmp_path / "out" / "PhysicalTable.csv")
    assert snap.id_col == parsed.id_col == ":ID(PhysicalTable)"
    assert snap.prop_cols == parsed.prop_cols
    pd.testing.assert_frame_equal(snap.df, parsed.df)


# ---------------------------------------------------------------------------
# adopt_csv_dir
# ---------------------------------------------------------------------------


def test_adopt_csv_dir_rebuilds_state_without_changes(tmp_path):
    """目录收编：不计入增量；重复收编幂等。"""
    out = tmp_path / "out"
    out.mkdir()
    (out / "PhysicalTable.csv").write_text(
        ":ID(PhysicalTable),full_table_name,name\nPT1,ds.s.a,A\n", encoding="utf-8"
    )
    repo = MetadataRepository(tmp_path / "meta.sqlite3")
    repo.adopt_csv_dir(out)

    assert repo.take_changes()["totals"] == {"added": 0, "updated": 0, "skipped": 0}
    snap = repo.snapshot()
    assert snap["PhysicalTable.csv"].df[":ID(PhysicalTable)"].tolist() == ["PT1"]

    repo.adopt_csv_dir(out)
    repo.export_csv(tmp_path / "out2")
    assert (tmp_path / "out2" / "PhysicalTable.csv").read_text(encoding="utf-8") == (
        out / "PhysicalTable.csv"
    ).read_text(encoding="utf-8")


def test_adopt_csv_dir_heals_legacy_node_products(tmp_path):
    """历史产物治愈：:ID 与 node_id 双列并存去重；缺 ID 列按业务键重生成。"""
    out = tmp_path / "out"
    out.mkdir()
    (out / "Col.csv").write_text(
        ":ID(Col),column,name,node_id\nCO1,ds.s.a.t.c,C,CO1\n", encoding="utf-8"
    )
    (out / "Standard.csv").write_text("standard_id,name\nstd1,S1\n", encoding="utf-8")

    repo = MetadataRepository(tmp_path / "meta.sqlite3")
    repo.adopt_csv_dir(out)
    repo.export_csv(tmp_path / "out2")

    col_text = (tmp_path / "out2" / "Col.csv").read_text(encoding="utf-8")
    assert col_text.splitlines()[0] == ":ID(Col),column,name"
    assert col_text.splitlines()[1] == "CO1,ds.s.a.t.c,C"
    std_text = (tmp_path / "out2" / "Standard.csv").read_text(encoding="utf-8")
    assert std_text.splitlines()[0] == ":ID(Standard),standard_id,name"
    assert std_text.splitlines()[1].startswith("ST")


def test_adopt_csv_dir_skips_malformed_headers(tmp_path):
    """表头不合约定的文件跳过（口径不变）。"""
    out = tmp_path / "out"
    out.mkdir()
    (out / "PhysicalTable.csv").write_text("id,name\nX,bad\n", encoding="utf-8")
    repo = MetadataRepository(tmp_path / "meta.sqlite3")
    repo.adopt_csv_dir(out)
    assert "PhysicalTable.csv" not in repo.snapshot()


def test_pending_changes_accumulate_per_entity(tmp_path):
    """增量按实体累计（import-delta.json 的累计口径）。"""
    repo = MetadataRepository(tmp_path / "meta.sqlite3")
    repo.apply(
        repo.diff(
            {"PhysicalTable": _pt_frame({"node_id": "PTA", "full_table_name": "a"})}
        )
    )
    repo.apply(
        repo.diff(
            {
                "PhysicalTable": _pt_frame(
                    {"node_id": "PTA", "full_table_name": "a", "name": "A2"}
                )
            }
        )
    )
    changes = repo.take_changes()
    assert changes["nodes"]["PhysicalTable"] == {
        "added": 1,
        "updated": 1,
        "skipped": 0,
    }
    assert changes["totals"] == {"added": 1, "updated": 1, "skipped": 0}


def test_report_changes_json_roundtrip_matches_report_shape(tmp_path):
    """report_changes / take_changes 输出可直接进 import-report（三键含 totals）。"""
    repo = MetadataRepository(tmp_path / "meta.sqlite3")
    cs = repo.diff(
        {
            "HAS_COLUMN": pd.DataFrame(
                columns=[":START_ID(PhysicalTable)", ":END_ID(Col)"]
            )
        }
    )
    repo.apply(cs)
    report_like = {"changes": repo.take_changes()}
    assert json.loads(json.dumps(report_like))["changes"]["edges"]["HAS_COLUMN"] == {
        "added": 0,
        "updated": 0,
        "skipped": 0,
    }
