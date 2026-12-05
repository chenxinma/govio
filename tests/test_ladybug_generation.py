"""代际指针测试（docs/plans/2026-12-05-concurrency-locking-design.md L1'）

覆盖：
- CURRENT 指针解析（无指针直连 / 有指针指向当前代）
- 新代分配递增、copy_current 复制基底、原子切换
- GC 保留当前 + 上一代、清理直连旧库
- 端到端：rebuild 切换后读者见完整新版，upsert 复制代后数据累积
"""

import csv
from pathlib import Path

from govio.graph.ladybug_generation import (
    current_pointer_path,
    delete_generations,
    gc_generations,
    materialize_new_gen,
    next_gen_path,
    resolve_db_path,
    switch_generation,
)
from govio.graph.ladybug_graph import LadybugGraph
from govio.graph.ladybug_loader import import_csv_to_ladybug, upsert_csv_to_ladybug

# ---------------------------------------------------------------------------
# 纯文件逻辑（不依赖 ladybug 引擎）
# ---------------------------------------------------------------------------


def test_resolve_without_pointer_returns_base(tmp_path):
    db_path = tmp_path / "ontology.lbdb"
    assert resolve_db_path(db_path) == db_path


def test_switch_generation_and_resolve(tmp_path):
    db_path = tmp_path / "ontology.lbdb"
    gen = tmp_path / "ontology.lbdb.gen1"
    gen.write_text("x", encoding="utf-8")
    switch_generation(db_path, gen)
    assert resolve_db_path(db_path) == gen
    assert current_pointer_path(db_path).read_text(encoding="utf-8").strip() == gen.name


def test_next_gen_path_increments_and_avoids_collision(tmp_path):
    db_path = tmp_path / "ontology.lbdb"
    assert next_gen_path(db_path).name == "ontology.lbdb.gen1"
    (tmp_path / "ontology.lbdb.gen1").write_text("x", encoding="utf-8")
    (tmp_path / "ontology.lbdb.gen3").write_text("x", encoding="utf-8")
    assert next_gen_path(db_path).name == "ontology.lbdb.gen4"


def test_materialize_copy_current(tmp_path):
    db_path = tmp_path / "ontology.lbdb"
    db_path.write_text("data", encoding="utf-8")
    gen = materialize_new_gen(db_path, copy_current=True)
    assert gen.exists()
    assert gen.read_text(encoding="utf-8") == "data"
    # 原文件不动
    assert db_path.read_text(encoding="utf-8") == "data"


def test_materialize_no_copy_for_rebuild(tmp_path):
    db_path = tmp_path / "ontology.lbdb"
    db_path.write_text("data", encoding="utf-8")
    gen = materialize_new_gen(db_path, copy_current=False)
    assert not gen.exists()


def test_gc_keeps_two_newest_and_cleans_legacy_base(tmp_path):
    db_path = tmp_path / "ontology.lbdb"
    for i in (1, 2, 3):
        (tmp_path / f"ontology.lbdb.gen{i}").write_text("x", encoding="utf-8")
    db_path.write_text("legacy", encoding="utf-8")
    switch_generation(db_path, tmp_path / "ontology.lbdb.gen3")
    gc_generations(db_path)

    assert not (tmp_path / "ontology.lbdb.gen1").exists()
    assert (tmp_path / "ontology.lbdb.gen2").exists()
    assert (tmp_path / "ontology.lbdb.gen3").exists()
    assert not db_path.exists()  # 直连旧库已清理


def test_delete_generations_removes_all(tmp_path):
    db_path = tmp_path / "ontology.lbdb"
    db_path.write_text("legacy", encoding="utf-8")
    gen = materialize_new_gen(db_path, copy_current=True)
    switch_generation(db_path, gen)
    delete_generations(db_path)
    assert list(tmp_path.glob("ontology.lbdb*")) == []


# ---------------------------------------------------------------------------
# 端到端（rebuild / upsert 通过代际指针）
# ---------------------------------------------------------------------------


def _write_tables_csv(csv_dir: Path, rows: list[list[str]]) -> None:
    csv_dir.mkdir(parents=True, exist_ok=True)
    with open(csv_dir / "PhysicalTable.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([":ID(PhysicalTable)", "full_table_name", "name"])
        w.writerows(rows)


def test_generation_e2e_rebuild_then_update(tmp_path):
    csv_dir = tmp_path / "csv"
    db_path = tmp_path / "ontology.lbdb"

    # 初始直连库
    _write_tables_csv(csv_dir, [["PT1", "db.dbo.T1", "T1"]])
    import_csv_to_ladybug(csv_dir, str(db_path))

    # rebuild 流程：新代写入 → 原子切换 → GC
    gen = materialize_new_gen(str(db_path), copy_current=False)
    _write_tables_csv(csv_dir, [["PT2", "db.dbo.T2", "T2"]])
    import_csv_to_ladybug(csv_dir, str(gen))
    switch_generation(str(db_path), gen)
    gc_generations(str(db_path))

    # 读者经指针见完整新版（PT1 整体消失，绝无半态）
    g = LadybugGraph(str(db_path), read_only=True)
    rows = g.query("MATCH (t:PhysicalTable) RETURN t.id ORDER BY t.id")
    assert rows == [["PT2"]]
    assert resolve_db_path(str(db_path)) == gen

    # upsert 流程：复制当前代为基底 → 增量写入 → 切换
    gen2 = materialize_new_gen(str(db_path), copy_current=True)
    assert gen2.exists()
    _write_tables_csv(csv_dir, [["PT3", "db.dbo.T3", "T3"]])
    upsert_csv_to_ladybug(csv_dir, str(gen2))
    switch_generation(str(db_path), gen2)
    gc_generations(str(db_path))

    # 旧代数据保留 + 新增数据可见
    g2 = LadybugGraph(str(db_path), read_only=True)
    rows = g2.query("MATCH (t:PhysicalTable) RETURN t.id ORDER BY t.id")
    assert rows == [["PT2"], ["PT3"]]
    # GC 保留当前 + 上一代
    assert gen.exists()
    assert resolve_db_path(str(db_path)) == gen2


def test_failed_import_keeps_old_generation(tmp_path):
    """写入失败不切换指针：读者仍见完整旧版"""
    csv_dir = tmp_path / "csv"
    db_path = tmp_path / "ontology.lbdb"

    _write_tables_csv(csv_dir, [["PT1", "db.dbo.T1", "T1"]])
    import_csv_to_ladybug(csv_dir, str(db_path))
    gen1 = materialize_new_gen(str(db_path), copy_current=False)
    import_csv_to_ladybug(csv_dir, str(gen1))
    switch_generation(str(db_path), gen1)

    # 模拟失败：新代写入中抛错，不调用 switch_generation
    gen2 = materialize_new_gen(str(db_path), copy_current=True)
    gen2.unlink()  # 模拟写入失败后的新代清理

    g = LadybugGraph(str(db_path), read_only=True)
    rows = g.query("MATCH (t:PhysicalTable) RETURN t.id")
    assert rows == [["PT1"]]  # 旧版完整可见
    assert resolve_db_path(str(db_path)) == gen1
