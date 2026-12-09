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
import pytest

from govio.metadata.repository import (
    ChangeSet,
    DanglingReferenceError,
    EntityChanges,
    IngestViolationError,
    MetadataRepository,
    WaveViolationError,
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


def test_classify_rows_keeps_input_row_categories():
    """classify_rows 输入行口径不动：三键计数（deleted 属快照 diff，不在输入行分类）。"""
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
    assert first["totals"] == {"added": 2, "updated": 0, "skipped": 0, "deleted": 0}

    repo.apply(repo.diff({"PhysicalTable": frame()}))
    second = repo.take_changes()
    assert second["totals"] == {"added": 0, "updated": 0, "skipped": 2, "deleted": 0}
    assert second["nodes"]["PhysicalTable"] == {
        "added": 0,
        "updated": 0,
        "skipped": 2,
        "deleted": 0,
    }
    assert repo.take_changes()["totals"] == {
        "added": 0,
        "updated": 0,
        "skipped": 0,
        "deleted": 0,
    }


def test_report_changes_includes_deleted_count(tmp_path):
    """report_changes 四键口径（A5 授权的形状扩展：changes 增 deleted 计数）。"""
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
    assert report["totals"] == {"added": 1, "updated": 0, "skipped": 0, "deleted": 0}
    assert set(report["nodes"]["PhysicalTable"]) == {
        "added",
        "updated",
        "skipped",
        "deleted",
    }
    assert changes.nodes["PhysicalTable"].deleted.empty


def _seed_wave1_and_metrics(repo):
    """Wave 4 前置（PT/Col）+ Metric 端点节点（内核校验用例共用夹具）。"""
    repo.apply(
        repo.diff(
            {
                "PhysicalTable": _pt_frame(
                    {"node_id": "PT1", "full_table_name": "ds.s.a", "name": "A"}
                ),
                "Col": _col_frame(
                    {"node_id": "CO1", "column": "ds.s.a.x", "name": "X"}
                ),
                "Metric": pd.DataFrame(
                    [
                        {"node_id": "ME1", "code": "m1", "name": "M1"},
                        {"node_id": "ME2", "code": "m2", "name": "M2"},
                    ]
                ),
            }
        )
    )


def test_edge_export_filters_all_empty_meta_columns(tmp_path):
    """边导出列序：去重键置首 + 非空元数据列（全空剔除，merge 同口径）。"""
    repo = MetadataRepository(tmp_path / "meta.sqlite3")
    _seed_wave1_and_metrics(repo)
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

    assert repo.take_changes()["totals"] == {
        "added": 0,
        "updated": 0,
        "skipped": 0,
        "deleted": 0,
    }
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
        "deleted": 0,
    }
    assert changes["totals"] == {
        "added": 1,
        "updated": 1,
        "skipped": 0,
        "deleted": 0,
    }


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
        "deleted": 0,
    }


# ---------------------------------------------------------------------------
# 摄取波次校验（A5：Wave DAG 内核强制，apply 整批校验先行）
# ---------------------------------------------------------------------------


def test_wave_violation_metric_before_meta_reports_missing_wave(tmp_path):
    """先 metric 后 meta：可读错误报缺哪个前置 Wave 的什么实体，不落库。"""
    repo = MetadataRepository(tmp_path / "meta.sqlite3")
    metric = pd.DataFrame([{"node_id": "ME1", "code": "m1", "name": "M"}])

    with pytest.raises(WaveViolationError) as exc:
        repo.apply(repo.diff({"Metric": metric}))

    msg = str(exc.value)
    assert "Metric（Wave 4）" in msg
    assert "Wave 1 的 PhysicalTable、Col" in msg
    assert "meta meta" in msg
    assert repo.node_frame("Metric") is None
    assert repo.take_changes()["totals"]["added"] == 0


def test_wave_violation_complies_with_before_col(tmp_path):
    """COMPLIES_WITH 先于 Col：报缺 Wave 1 的 Col。"""
    repo = MetadataRepository(tmp_path / "meta.sqlite3")
    edge = pd.DataFrame([{":START_ID(Col)": "CO1", ":END_ID(Standard)": "ST1"}])

    with pytest.raises(WaveViolationError) as exc:
        repo.apply(repo.diff({"COMPLIES_WITH": edge}))

    msg = str(exc.value)
    assert "COMPLIES_WITH（Wave 3）" in msg
    assert "Wave 1 的 Col" in msg


def test_wave_prerequisites_satisfied_within_same_batch(tmp_path):
    """前置实体与依赖实体同批到达即合法（原子批共现）。"""
    repo = MetadataRepository(tmp_path / "meta.sqlite3")
    repo.apply(
        repo.diff(
            {
                "PhysicalTable": _pt_frame(
                    {"node_id": "PT1", "full_table_name": "ds.s.a", "name": "A"}
                ),
                "Col": _col_frame(
                    {"node_id": "CO1", "column": "ds.s.a.x", "name": "X"}
                ),
                "RELATES_TO": pd.DataFrame(
                    [
                        {
                            ":START_ID(PhysicalTable)": "PT1",
                            ":END_ID(PhysicalTable)": "PT1",
                            "relationship_type": "self",
                        }
                    ]
                ),
            }
        )
    )
    assert len(repo.snapshot()["RELATES_TO.csv"].df) == 1


def test_dangling_reference_rejected_with_readable_error(tmp_path):
    """引用完整性升为内核校验：端点引用不存在的节点报可读错误。"""
    repo = MetadataRepository(tmp_path / "meta.sqlite3")
    _seed_wave1_and_metrics(repo)
    edge = pd.DataFrame(
        [
            {
                ":START_ID(Metric)": "ME1",
                ":END_ID(Metric)": "ME404",
                "change_description": "x",
            }
        ]
    )

    with pytest.raises(DanglingReferenceError) as exc:
        repo.apply(repo.diff({"SUPERSEDES": edge}))

    msg = str(exc.value)
    assert "SUPERSEDES" in msg
    assert "ME404" in msg
    assert "Metric 节点" in msg


def test_wave1_batch_partial_failure_leaves_no_half_state(tmp_path):
    """同批 Wave 1 部分失败不落半态（原子性：校验先行 + 写路径回滚）。"""
    repo = MetadataRepository(tmp_path / "meta.sqlite3")
    batch = {
        "PhysicalTable": _pt_frame(
            {"node_id": "PT1", "full_table_name": "ds.s.a", "name": "A"}
        ),
        "Col": _col_frame({"node_id": "CO1", "column": "ds.s.a.x", "name": "X"}),
        "Datasource": _pt_frame({"node_id": "DS1", "datasource_name": "ds"}),
        "HAS_COLUMN": pd.DataFrame(
            [
                {":START_ID(PhysicalTable)": "PT1", ":END_ID(Col)": "CO1"},
                {":START_ID(PhysicalTable)": "PT1", ":END_ID(Col)": "CO404"},
            ]
        ),
        "OWNS": pd.DataFrame(
            columns=[":START_ID(Datasource)", ":END_ID(PhysicalTable)"]
        ),
    }

    with pytest.raises(DanglingReferenceError):
        repo.apply(repo.diff(batch))

    assert repo.snapshot() == {}
    assert repo.take_changes()["totals"] == {
        "added": 0,
        "updated": 0,
        "skipped": 0,
        "deleted": 0,
    }


# ---------------------------------------------------------------------------
# 删除语义（A5：源侧事实快照 diff vs 治理决策永不自动删）
# ---------------------------------------------------------------------------


def test_source_fact_snapshot_diff_counts_deleted(tmp_path):
    """源侧事实消失 → deleted 分类 + 状态移除 + 口径计数。"""
    repo = MetadataRepository(tmp_path / "meta.sqlite3")
    repo.apply(
        repo.diff(
            {
                "PhysicalTable": _pt_frame(
                    {"node_id": "PTA", "full_table_name": "ds.s.a", "name": "A"},
                    {"node_id": "PTB", "full_table_name": "ds.s.b", "name": "B"},
                )
            }
        )
    )
    repo.take_changes()

    cs = repo.diff(
        {
            "PhysicalTable": _pt_frame(
                {"node_id": "PTA", "full_table_name": "ds.s.a", "name": "A"}
            )
        }
    )
    assert cs.nodes["PhysicalTable"].counts() == {
        "added": 0,
        "updated": 0,
        "skipped": 1,
        "deleted": 1,
    }
    assert cs.nodes["PhysicalTable"].deleted["full_table_name"].tolist() == ["ds.s.b"]

    repo.apply(cs)
    snap = repo.snapshot()["PhysicalTable.csv"].df
    assert snap["full_table_name"].tolist() == ["ds.s.a"]
    assert repo.take_changes()["totals"]["deleted"] == 1


def test_cross_datasource_snapshot_keeps_other_namespace(tmp_path):
    """跨数据源快照互不干扰：未覆盖命名空间的行不判 deleted（多源多次 meta meta）。"""
    repo = MetadataRepository(tmp_path / "meta.sqlite3")
    repo.apply(
        repo.diff(
            {
                "PhysicalTable": _pt_frame(
                    {"node_id": "PT1", "full_table_name": "ds1.s.a", "name": "A"},
                    {"node_id": "PT2", "full_table_name": "ds2.s.b", "name": "B"},
                )
            }
        )
    )

    cs = repo.diff(
        {
            "PhysicalTable": _pt_frame(
                {"node_id": "PT1", "full_table_name": "ds1.s.a", "name": "A"}
            )
        }
    )
    assert cs.nodes["PhysicalTable"].counts()["deleted"] == 0
    repo.apply(cs)
    assert len(repo.snapshot()["PhysicalTable.csv"].df) == 2


def test_wave1_structural_edges_retire_with_source_facts(tmp_path):
    """Wave 1 结构边（HAS_COLUMN/OWNS）随源侧事实同批退休，不留孤儿边。"""
    repo = MetadataRepository(tmp_path / "meta.sqlite3")

    def batch(tables, cols):
        return {
            "PhysicalTable": _pt_frame(*tables),
            "Col": _col_frame(*cols),
            "Datasource": _pt_frame({"node_id": "DS1", "datasource_name": "ds"}),
            "HAS_COLUMN": pd.DataFrame(
                [
                    {
                        ":START_ID(PhysicalTable)": t["node_id"],
                        ":END_ID(Col)": c["node_id"],
                    }
                    for t, c in zip(tables, cols, strict=True)
                ]
            ),
            "OWNS": pd.DataFrame(
                [
                    {
                        ":START_ID(Datasource)": "DS1",
                        ":END_ID(PhysicalTable)": t["node_id"],
                    }
                    for t in tables
                ]
            ),
        }

    repo.apply(
        repo.diff(
            batch(
                [
                    {"node_id": "PTA", "full_table_name": "ds.s.a", "name": "A"},
                    {"node_id": "PTB", "full_table_name": "ds.s.b", "name": "B"},
                ],
                [
                    {"node_id": "COA", "column": "ds.s.a.x", "name": "X"},
                    {"node_id": "COB", "column": "ds.s.b.y", "name": "Y"},
                ],
            )
        )
    )
    repo.take_changes()

    cs = repo.diff(
        batch(
            [{"node_id": "PTA", "full_table_name": "ds.s.a", "name": "A"}],
            [{"node_id": "COA", "column": "ds.s.a.x", "name": "X"}],
        )
    )
    assert cs.edges["HAS_COLUMN"].counts()["deleted"] == 1
    assert cs.edges["OWNS"].counts()["deleted"] == 1
    repo.apply(cs)
    assert len(repo.snapshot()["HAS_COLUMN.csv"].df) == 1
    assert len(repo.snapshot()["OWNS.csv"].df) == 1


def test_governance_decisions_never_auto_deleted(tmp_path):
    """治理决策消失 → 不计 deleted 不自动删（贯标/关系/指标）。"""
    repo = MetadataRepository(tmp_path / "meta.sqlite3")
    _seed_wave1_and_metrics(repo)
    repo.apply(
        repo.diff(
            {
                "RELATES_TO": pd.DataFrame(
                    [
                        {
                            ":START_ID(PhysicalTable)": "PT1",
                            ":END_ID(PhysicalTable)": "PT1",
                            "relationship_type": "one",
                        },
                        {
                            ":START_ID(PhysicalTable)": "PT1",
                            ":END_ID(PhysicalTable)": "PT1",
                            "relationship_type": "two",
                        },
                    ]
                )
            }
        )
    )
    repo.take_changes()

    cs = repo.diff(
        {
            "RELATES_TO": pd.DataFrame(
                [
                    {
                        ":START_ID(PhysicalTable)": "PT1",
                        ":END_ID(PhysicalTable)": "PT1",
                        "relationship_type": "one",
                    }
                ]
            ),
            "Metric": pd.DataFrame([{"node_id": "ME1", "code": "m1", "name": "M1"}]),
        }
    )
    assert cs.edges["RELATES_TO"].counts()["deleted"] == 0
    assert cs.nodes["Metric"].counts()["deleted"] == 0

    repo.apply(cs)
    assert len(repo.snapshot()["RELATES_TO.csv"].df) == 2
    assert len(repo.snapshot()["Metric.csv"].df) == 2
    assert repo.take_changes()["totals"]["deleted"] == 0


# ---------------------------------------------------------------------------
# 分类 diff 键语义补强（A5：消费 graphmodel diff_key / dynamic_attrs）
# ---------------------------------------------------------------------------


def test_relates_to_diff_key_includes_relationship_type(tmp_path):
    """RELATES_TO 按 (source, target, relationship_type)：同端点不同类型不算更新。"""
    repo = MetadataRepository(tmp_path / "meta.sqlite3")
    _seed_wave1_and_metrics(repo)
    edges = pd.DataFrame(
        [
            {
                ":START_ID(PhysicalTable)": "PT1",
                ":END_ID(PhysicalTable)": "PT1",
                "relationship_type": "one",
                "description": "D1",
            },
            {
                ":START_ID(PhysicalTable)": "PT1",
                ":END_ID(PhysicalTable)": "PT1",
                "relationship_type": "two",
                "description": "D2",
            },
        ]
    )
    assert repo.diff({"RELATES_TO": edges}).edges["RELATES_TO"].counts()["added"] == 2
    repo.apply(repo.diff({"RELATES_TO": edges}))

    changed = edges.copy()
    changed.loc[0, "description"] = "D1b"
    cs = repo.diff({"RELATES_TO": changed})
    assert cs.edges["RELATES_TO"].counts() == {
        "added": 0,
        "updated": 1,
        "skipped": 1,
        "deleted": 0,
    }


def test_complies_with_diff_key_is_column_and_standard(tmp_path):
    """COMPLIES_WITH 按 (column, standard_id) 分类。"""
    repo = MetadataRepository(tmp_path / "meta.sqlite3")
    repo.apply(
        repo.diff(
            {
                "Col": _col_frame(
                    {"node_id": "CO1", "column": "ds.s.a.x", "name": "X"}
                ),
                "Standard": _pt_frame(
                    {"node_id": "ST1", "standard_id": "s1", "name": "S1"}
                ),
                "COMPLIES_WITH": pd.DataFrame(
                    [{":START_ID(Col)": "CO1", ":END_ID(Standard)": "ST1"}]
                ),
            }
        )
    )
    repo.take_changes()

    cs = repo.diff(
        {
            "COMPLIES_WITH": pd.DataFrame(
                [{":START_ID(Col)": "CO1", ":END_ID(Standard)": "ST1"}]
            )
        }
    )
    assert cs.edges["COMPLIES_WITH"].counts() == {
        "added": 0,
        "updated": 0,
        "skipped": 1,
        "deleted": 0,
    }


def test_standard_diff_tolerates_pivot_column_drift():
    """Standard 属性 diff 容忍 pivot 动态列漂移：列集增减不算更新，列值变化才算。"""
    existing = pd.DataFrame([{"standard_id": "s1", "name": "N", "ref_code": "R1"}])
    drifted = pd.DataFrame([{"standard_id": "s1", "name": "N", "unit_code": "U1"}])
    changed = pd.DataFrame([{"standard_id": "s1", "name": "N2", "ref_code": "R1"}])

    assert row_categories(
        drifted, existing, ["standard_id"], tolerate_attr_drift=True
    ) == ["skipped"]
    assert row_categories(
        changed, existing, ["standard_id"], tolerate_attr_drift=True
    ) == ["updated"]
    # 默认口径（非动态列实体）不动：列集变化即属性比对不等 → updated
    assert row_categories(drifted, existing, ["standard_id"]) == ["updated"]


def test_standard_snapshot_deleted_is_entity_wide(tmp_path):
    """Standard 全量快照（standard_id 属性 diff）：已有 standard_id 不在输入 → deleted。"""
    repo = MetadataRepository(tmp_path / "meta.sqlite3")
    repo.apply(
        repo.diff(
            {
                "Standard": _pt_frame(
                    {"node_id": "ST1", "standard_id": "s1", "name": "N1"},
                    {"node_id": "ST2", "standard_id": "s2", "name": "N2"},
                )
            }
        )
    )

    cs = repo.diff(
        {"Standard": _pt_frame({"node_id": "ST1", "standard_id": "s1", "name": "N1"})}
    )
    assert cs.nodes["Standard"].counts()["deleted"] == 1
    repo.apply(cs)
    assert repo.snapshot()["Standard.csv"].df["standard_id"].tolist() == ["s1"]


def test_peek_changes_does_not_clear(tmp_path):
    """peek_changes 只读不清零，take_changes 取走清零（PR#29 评审 #2 支撑语义）。"""
    repo = MetadataRepository(tmp_path / "meta.sqlite3")
    repo.apply(
        repo.diff(
            {
                "Standard": _pt_frame(
                    {"node_id": "ST1", "standard_id": "s1", "name": "N"}
                )
            }
        )
    )
    peek1 = repo.peek_changes()
    peek2 = repo.peek_changes()
    assert peek1 == peek2
    assert peek1["totals"]["added"] == 1
    assert repo.take_changes() == peek1
    after = repo.peek_changes()
    assert after["totals"]["added"] == 0
    assert after["totals"]["deleted"] == 0


def test_wave_table_covers_all_graphmodel_entities():
    """防漂移（PR#29 评审 #3）：graphmodel 新增实体必须同步声明摄取波次。"""
    from govio.graphmodel import EDGE_SPECS, NODE_SPECS
    from govio.metadata.repository import WAVE_ENTITIES

    declared = {s.node_type for s in NODE_SPECS} | {s.edge_type for s in EDGE_SPECS}
    assert set(WAVE_ENTITIES) == declared


def test_wave_check_unknown_entity_readable_error(tmp_path, monkeypatch):
    """WAVE_ENTITIES 缺实体时抛可读错误而非 KeyError（PR#29 评审 #3）。"""
    from govio.metadata.repository import WAVE_ENTITIES

    repo = MetadataRepository(tmp_path / "meta.sqlite3")
    cs = repo.diff({"Standard": _pt_frame({"node_id": "ST1", "standard_id": "s1"})})
    monkeypatch.setattr(
        "govio.metadata.repository.WAVE_ENTITIES",
        {k: v for k, v in WAVE_ENTITIES.items() if k != "Standard"},
    )
    with pytest.raises(IngestViolationError, match="未声明摄取波次"):
        repo.apply(cs)
