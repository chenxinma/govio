"""meta rel / meta graph CSV 表头兼容 + --mode update 旧库兼容回归（0.8.0 缺陷修复）。

缺陷 1：meta rel 产物 RELATES_TO.csv 可能带杂散前置列 source,target（0 有效关系
导出写脏表头、二次导出 merge 并入），meta graph 导入报 Binder 裸异常。
缺陷 2：--mode update 对旧版表结构（缺 node_id 等属性列）报
Cannot find property node_id for n 裸异常。

round11 Q1 口径变更：0 有效关系不再写盘（既不落只含表头的空表，也不动既有
RELATES_TO.csv），`step_rel_export` 返回 False、`cmd_rel` 退出码 1（owner 2-零关系口径）。
"""

import argparse
import json

import pandas as pd
import pytest

from govio import LadybugGraph
from govio.cli.meta import cmd_rel, step_meta_export, step_rel_export
from govio.graph.ladybug_loader import (
    import_csv_to_ladybug,
    upsert_csv_to_ladybug,
)
from govio.metadata.repository import MetadataRepository

RELATES_TO_HEADER = [
    ":START_ID(PhysicalTable)",
    ":END_ID(PhysicalTable)",
    "relationship_type",
    "description",
    "source_columns",
    "target_columns",
]


@pytest.fixture
def duck_db(tmp_path):
    """构造只含 main schema 的临时 DuckDB 文件。"""
    import duckdb

    db_path = str(tmp_path / "t.duckdb")
    conn = duckdb.connect(db_path)
    conn.execute("CREATE TABLE a (x INTEGER, y VARCHAR)")
    conn.execute("CREATE TABLE b (x INTEGER)")
    conn.close()
    return db_path


@pytest.fixture
def rel_file(tmp_path):
    data = {
        "version": "1.0",
        "relationships": [
            {
                "source": {"PhysicalTable": "local.main.a", "Cols": ["x"]},
                "target": {"PhysicalTable": "local.main.b", "Cols": ["x"]},
                "relationship_type": "many_to_one",
                "description": "a.x 引用 b.x",
            }
        ],
    }
    path = tmp_path / "relationships.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return str(path)


# ---------------------------------------------------------------------------
# 缺陷 1：仓储收编/导出的写盘规范化
# ---------------------------------------------------------------------------


def test_repository_export_drops_legacy_stray_columns(tmp_path, capsys):
    """已有 CSV 带杂散列（source,target）时收编后表头规范、旧数据保留。"""
    rel_path = tmp_path / "RELATES_TO.csv"
    rel_path.write_text(
        "source,target,:START_ID(PhysicalTable),:END_ID(PhysicalTable),"
        "relationship_type,description\n"
        ",,PT0,PT9,one_to_one,旧数据\n",
        encoding="utf-8",
    )
    # A5 内核校验前置：Wave 1 节点（边端点 + Col）随目录收编，RELATES_TO 才可应用
    (tmp_path / "PhysicalTable.csv").write_text(
        ":ID(PhysicalTable),full_table_name,name\n"
        "PT0,ds.s.t0,T0\nPT9,ds.s.t9,T9\nPT1,ds.s.t1,T1\nPT2,ds.s.t2,T2\n",
        encoding="utf-8",
    )
    (tmp_path / "Col.csv").write_text(
        ":ID(Col),column,name\nCO1,ds.s.t1.c,C\n",
        encoding="utf-8",
    )
    new_df = pd.DataFrame(
        [
            {
                ":START_ID(PhysicalTable)": "PT1",
                ":END_ID(PhysicalTable)": "PT2",
                "relationship_type": "many_to_one",
                "description": "新数据",
            }
        ]
    )

    repo = MetadataRepository(tmp_path / "meta.sqlite3")
    repo.adopt_csv_dir(tmp_path)
    repo.apply(repo.diff({"RELATES_TO": new_df}))
    repo.export_csv(tmp_path)

    lines = rel_path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == ",".join(
        [
            ":START_ID(PhysicalTable)",
            ":END_ID(PhysicalTable)",
            "relationship_type",
            "description",
        ]
    )
    snap = repo.snapshot()["RELATES_TO.csv"].df
    assert len(snap) == 2
    assert snap["description"].tolist() == ["旧数据", "新数据"]
    assert "source" not in snap.columns and "target" not in snap.columns
    assert "source" in capsys.readouterr().err  # 丢弃杂散列有可读告警


def test_rel_export_with_legacy_relates_to_is_normalized_and_importable(
    duck_db, rel_file, tmp_path
):
    """缺陷 1 回归：旧版杂散列表头经 meta rel 重跑后规范，且能被 ladybug 导入。"""
    out = tmp_path / "out"
    assert step_meta_export(
        out, source="duckdb", db_path=duck_db, schemas=["main"], datasource_name="local"
    )

    # 模拟 0.8.0 产物：杂散 source,target 前置列 + 一行旧边
    tables = pd.read_csv(out / "PhysicalTable.csv")
    pt_ids = tables[":ID(PhysicalTable)"].tolist()
    (out / "RELATES_TO.csv").write_text(
        "source,target,:START_ID(PhysicalTable),:END_ID(PhysicalTable),"
        "relationship_type,description,source_columns,target_columns\n"
        f",,{pt_ids[0]},{pt_ids[1]},one_to_one,旧数据,x,x\n",
        encoding="utf-8",
    )

    step_rel_export(out, rel_file)

    header = (out / "RELATES_TO.csv").read_text(encoding="utf-8").splitlines()[0]
    assert header == ",".join(RELATES_TO_HEADER)

    db_path = str(tmp_path / "ontology.lbdb")
    import_csv_to_ladybug(out, db_path)
    g = LadybugGraph(db_path, read_only=True)
    rows = g.query("MATCH ()-[r:RELATES_TO]->() RETURN r.relationship_type")
    assert len(rows) == 2  # 旧边保留 + 新边入库
    assert sorted(r[0] for r in rows) == ["many_to_one", "one_to_one"]


def _write_unmatched_rel_file(tmp_path):
    """一份表引用全不匹配的关系文件（0 条有效关系）。"""
    bad_rel = tmp_path / "bad.json"
    bad_rel.write_text(
        json.dumps(
            {
                "version": "1.0",
                "relationships": [
                    {
                        "source": {"PhysicalTable": "local.main.nope", "Cols": ["x"]},
                        "target": {"PhysicalTable": "local.main.b", "Cols": ["x"]},
                        "relationship_type": "many_to_one",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return str(bad_rel)


def _write_mixed_rel_file(tmp_path):
    """3 条关系：2 条有效 + 1 条表名写错（裁决-2：整份文件失败，不部分成功）。"""
    mixed = tmp_path / "mixed.json"
    mixed.write_text(
        json.dumps(
            {
                "version": "1.0",
                "relationships": [
                    {
                        "source": {"PhysicalTable": "local.main.a", "Cols": ["x"]},
                        "target": {"PhysicalTable": "local.main.b", "Cols": ["x"]},
                        "relationship_type": "many_to_one",
                        "description": "有效边 1",
                    },
                    {
                        "source": {"PhysicalTable": "local.main.b", "Cols": ["x"]},
                        "target": {"PhysicalTable": "local.main.a", "Cols": ["x"]},
                        "relationship_type": "many_to_one",
                        "description": "有效边 2",
                    },
                    {
                        # 拼错的 schema 名：无任何后缀匹配，整份文件必须先失败
                        "source": {"PhysicalTable": "local.mian.a", "Cols": ["x"]},
                        "target": {"PhysicalTable": "local.main.b", "Cols": ["x"]},
                        "relationship_type": "many_to_one",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    return str(mixed)


def _seed_relates_to(out):
    """写入一份既有 RELATES_TO.csv（1 条边），返回逐字节基线。"""
    pt_ids = pd.read_csv(out / "PhysicalTable.csv")[":ID(PhysicalTable)"].tolist()
    (out / "RELATES_TO.csv").write_text(
        ",".join(RELATES_TO_HEADER)
        + "\n"
        + f"{pt_ids[0]},{pt_ids[1]},one_to_one,既有边,x,x\n",
        encoding="utf-8",
    )
    return (out / "RELATES_TO.csv").read_bytes()


def test_rel_export_zero_relationships_leaves_csv_untouched(duck_db, tmp_path, capsys):
    """0 有效关系：不写盘、既有 RELATES_TO.csv 逐字节不变（owner 2-零关系口径）。

    修复前会把 CSV 落成仅表头（仓储快照删 + export_csv），等于静默抹除既有边，
    并以「✓ 已导出 0 个关系」退 0 的假成功收场。
    """
    out = tmp_path / "out"
    assert step_meta_export(
        out, source="duckdb", db_path=duck_db, schemas=["main"], datasource_name="local"
    )
    before = _seed_relates_to(out)
    capsys.readouterr()  # 丢弃 meta meta 阶段的 ✓ 输出，只看 rel 阶段

    assert step_rel_export(out, _write_unmatched_rel_file(tmp_path)) is False

    captured = capsys.readouterr()
    assert (out / "RELATES_TO.csv").read_bytes() == before
    assert "✓" not in captured.out and "✓" not in captured.err
    assert (
        "❌ 关系文件校验失败（存在无法解析的表引用，或没有有效关系），未导出 RELATES_TO.csv"
        in captured.err
    )
    # 原因含首个未匹配表名与全限定名指引（候选来源提示）
    assert "local.main.nope" in captured.err
    assert "表引用必须是 <datasource>.<schema>.<table>" in captured.err


def test_rel_export_zero_relationships_creates_no_csv(duck_db, tmp_path):
    """RELATES_TO.csv 不存在时也不被创建（不落只含表头的空表）。"""
    out = tmp_path / "out"
    assert step_meta_export(
        out, source="duckdb", db_path=duck_db, schemas=["main"], datasource_name="local"
    )
    assert not (out / "RELATES_TO.csv").exists()

    assert step_rel_export(out, _write_unmatched_rel_file(tmp_path)) is False

    assert not (out / "RELATES_TO.csv").exists()


def test_cmd_rel_zero_relationships_exits_1(duck_db, tmp_path, capsys):
    """cmd_rel 在 0 有效关系时以退出码 1 结束，且不打印 ✓、不动 CSV。"""
    out = tmp_path / "out"
    assert step_meta_export(
        out, source="duckdb", db_path=duck_db, schemas=["main"], datasource_name="local"
    )
    before = _seed_relates_to(out)
    capsys.readouterr()  # 丢弃 meta meta 阶段的 ✓ 输出，只看 rel 阶段

    with pytest.raises(SystemExit) as exc:
        cmd_rel(
            argparse.Namespace(
                file=_write_unmatched_rel_file(tmp_path), output=str(out)
            )
        )

    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert "✓" not in captured.out and "✓" not in captured.err
    assert "❌ 关系文件校验失败" in captured.err
    assert (out / "RELATES_TO.csv").read_bytes() == before


def test_rel_export_one_unresolved_ref_fails_whole_file(duck_db, tmp_path, capsys):
    """N 条有效 + 1 条表引用无法解析 → 整份文件失败，既有 CSV 逐字节不变。

    cli.md 退出码契约：「任一表引用无法解析（0 命中 / 多候选），即使其它关系有效」退 1。
    若降为「部分成功」就会静默丢边，并让既有 RELATES_TO.csv 被重写。
    """
    out = tmp_path / "out"
    assert step_meta_export(
        out, source="duckdb", db_path=duck_db, schemas=["main"], datasource_name="local"
    )
    before = _seed_relates_to(out)
    capsys.readouterr()  # 丢弃 meta meta 阶段的 ✓ 输出，只看 rel 阶段

    assert step_rel_export(out, _write_mixed_rel_file(tmp_path)) is False

    captured = capsys.readouterr()
    assert (out / "RELATES_TO.csv").read_bytes() == before
    assert "✓" not in captured.out and "✓" not in captured.err
    assert (
        "❌ 关系文件校验失败（存在无法解析的表引用，或没有有效关系），未导出 RELATES_TO.csv"
        in captured.err
    )
    # 拒绝列表只见那一条错误引用（两条有效关系的列校验不产生拒绝原因）
    assert "local.mian.a" in captured.err
    assert "表引用必须是 <datasource>.<schema>.<table>" in captured.err


def test_cmd_rel_one_unresolved_ref_exits_1(duck_db, tmp_path, capsys):
    """同上的 CLI 层：既有两条有效关系也不能把退出码降为 0。"""
    out = tmp_path / "out"
    assert step_meta_export(
        out, source="duckdb", db_path=duck_db, schemas=["main"], datasource_name="local"
    )
    before = _seed_relates_to(out)
    capsys.readouterr()

    with pytest.raises(SystemExit) as exc:
        cmd_rel(
            argparse.Namespace(file=_write_mixed_rel_file(tmp_path), output=str(out))
        )

    assert exc.value.code == 1
    assert "✓" not in capsys.readouterr().out
    assert (out / "RELATES_TO.csv").read_bytes() == before


# ---------------------------------------------------------------------------
# 缺陷 1 加重面：ladybug loader 边表容错
# ---------------------------------------------------------------------------


def _write_minimal_csvs(csv_dir, edge_text):
    csv_dir.mkdir(parents=True, exist_ok=True)
    (csv_dir / "PhysicalTable.csv").write_text(
        ":ID(PhysicalTable),full_table_name,name\nPT1,db.s.a,A\nPT2,db.s.b,B\n",
        encoding="utf-8",
    )
    (csv_dir / "RELATES_TO.csv").write_text(edge_text, encoding="utf-8")


def test_ladybug_import_tolerates_stray_edge_columns(tmp_path, capsys):
    """边表带全空杂散列（source,target）也能导入：丢弃杂散列、端点列重排兜底。"""
    csv_dir = tmp_path / "csv"
    _write_minimal_csvs(
        csv_dir,
        "source,target,:START_ID(PhysicalTable),:END_ID(PhysicalTable),relationship_type\n"
        ",,PT1,PT2,many_to_one\n",
    )
    db_path = str(tmp_path / "ontology.lbdb")

    import_csv_to_ladybug(csv_dir, db_path)

    assert "source" in capsys.readouterr().err  # 杂散列丢弃有可读告警
    g = LadybugGraph(db_path, read_only=True)
    rows = g.query(
        "MATCH (:PhysicalTable)-[r:RELATES_TO]->(:PhysicalTable) RETURN r.relationship_type"
    )
    assert rows == [["many_to_one"]]


def test_ladybug_edge_header_without_endpoints_raises_readable_error(tmp_path):
    """边表缺端点列时报可读错误，不再透出 Binder 裸异常。"""
    csv_dir = tmp_path / "csv"
    _write_minimal_csvs(
        csv_dir, "source,target,relationship_type\nPT1,PT2,many_to_one\n"
    )

    with pytest.raises(ValueError, match="表头不符合规范"):
        import_csv_to_ladybug(csv_dir, str(tmp_path / "ontology.lbdb"))


# ---------------------------------------------------------------------------
# 缺陷 2：--mode update 旧版表结构兼容
# ---------------------------------------------------------------------------


def test_upsert_on_legacy_schema_skips_missing_props_with_guidance(tmp_path, capsys):
    """旧库（无 node_id 属性列）+ 带 node_id 列的 CSV：增量更新成功并给迁移指引。"""
    csv_dir = tmp_path / "csv"
    db_path = str(tmp_path / "ontology.lbdb")
    _write_minimal_csvs(csv_dir, "")
    (csv_dir / "RELATES_TO.csv").unlink()
    # 旧版表结构：节点 CSV 不含 node_id 属性列
    import_csv_to_ladybug(csv_dir, db_path)

    # 模拟 0.8.0 历史产物：node_id 属性列混入节点 CSV
    (csv_dir / "PhysicalTable.csv").write_text(
        ":ID(PhysicalTable),full_table_name,name,node_id\n"
        "PT1,db.s.a,A2,PT1\n"
        "PT2,db.s.b,B2,PT2\n"
        "PT3,db.s.c,C3,PT3\n",
        encoding="utf-8",
    )

    upsert_csv_to_ladybug(
        csv_dir, db_path
    )  # 修复前报 Cannot find property node_id for n

    err = capsys.readouterr().err
    assert "node_id" in err and "--mode rebuild" in err  # 可读迁移指引
    g = LadybugGraph(db_path, read_only=True)
    rows = g.query("MATCH (n:PhysicalTable) RETURN n.name ORDER BY n.name")
    assert rows == [["A2"], ["B2"], ["C3"]]  # 其余属性正常合并


def test_repository_heals_legacy_node_headers(tmp_path):
    """node_id 只在内存中统一，导出不产出重复列；双列并存的历史产物被治愈。"""
    pt_path = tmp_path / "PhysicalTable.csv"
    pt_path.write_text(
        ":ID(PhysicalTable),full_table_name,name\nPT1,db.s.a,A\n", encoding="utf-8"
    )

    repo = MetadataRepository(tmp_path / "meta.sqlite3")
    repo.adopt_csv_dir(tmp_path)

    assert repo.node_frame("PhysicalTable")["node_id"].tolist() == ["PT1"]
    repo.export_csv(tmp_path)
    assert pt_path.read_text(encoding="utf-8").splitlines()[0] == (
        ":ID(PhysicalTable),full_table_name,name"
    )

    pt_path.write_text(
        ":ID(PhysicalTable),full_table_name,name,node_id\nPT1,db.s.a,A,PT1\n",
        encoding="utf-8",
    )
    repo.adopt_csv_dir(tmp_path)
    repo.export_csv(tmp_path)
    assert pt_path.read_text(encoding="utf-8").splitlines()[0] == (
        ":ID(PhysicalTable),full_table_name,name"
    )
