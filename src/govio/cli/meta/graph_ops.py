"""图与 assets 操作 —— `meta graph` / `meta import-schema` 的后端装载步骤

按配置的 graph backend（falkordb / ladybug）把 CSV 装载进图库，
并在成功后生成 assets 与导入校验报告。CSV→图库由 `govio.graph` 各 loader 负责。

Ladybug 写入采用 copy-on-write + CURRENT 代际指针（ladybug_generation），
读者任意时刻见完整旧版或完整新版。
"""

import contextlib
from pathlib import Path

from govio.core.assets_generator import AssetsGenerator
from govio.core.graph_factory import GraphFactory
from govio.errors import GovioLockError, GovioLockFatal
from govio.graph.falkordb_loader import import_csv_to_falkordb, upsert_csv_to_falkordb
from govio.graph.ladybug_generation import (
    current_pointer_path,
    delete_generations,
    gc_generations,
    materialize_new_gen,
    switch_generation,
)
from govio.graph.ladybug_loader import import_csv_to_ladybug, upsert_csv_to_ladybug
from govio.locks import DEFAULT_LOCK_TIMEOUT, advisory_lock
from govio.metadata.import_report import (
    REPORT_FILE,
    build_import_report,
    write_import_report,
)
from govio.metadata.repository import MetadataRepository

from ..config import ConfigManager


def _ladybug_write_lock(db_path: str, lock_wait: float | None, lock_fail_fast: bool):
    """Ladybug 图写入的 advisory 锁（写者串行化，退出码 5 契约）"""
    return advisory_lock(
        f"{db_path}.lock",
        timeout=DEFAULT_LOCK_TIMEOUT if lock_wait is None else lock_wait,
        fail_fast=lock_fail_fast,
    )


def _update_graph(
    output: Path,
    graph_mode: str,
    *,
    lock_wait: float | None = None,
    lock_fail_fast: bool = False,
) -> bool:
    """更新图数据库。返回是否成功。"""
    graph_config = ConfigManager().load()
    graph = graph_config.get("graph") or {}
    backend = graph.get("backend")
    incremental = graph_mode == "update"

    if backend == "falkordb":
        falkordb_cfg = graph.get("falkordb", {})
        host = falkordb_cfg.get("host", "localhost")
        port = falkordb_cfg.get("port", 6379)
        graph_name = falkordb_cfg.get("graph", "ontology")
        try:
            if incremental:
                upsert_csv_to_falkordb(output, host, port, graph_name)
                print("✓ FalkorDB 数据已更新")
            else:
                import_csv_to_falkordb(output, host, port, graph_name)
                print("✓ FalkorDB 数据已重建")
        except Exception as e:
            print(f"❌ 导入 FalkorDB 失败: {e}")
            return False
    elif backend == "ladybug":
        ladybug_cfg = graph.get("ladybug", {})
        db_path_val = ladybug_cfg.get("db_path")
        bp = ladybug_cfg.get("buffer_pool_size", 256 * 1024 * 1024)
        maxdb = ladybug_cfg.get("max_db_size", 1 * 1024 * 1024 * 1024)
        if not db_path_val:
            print("❌ Ladybug 配置缺少 db_path，跳过图数据更新")
            return False
        try:
            with _ladybug_write_lock(db_path_val, lock_wait, lock_fail_fast):
                # copy-on-write：新代上写入，成功后原子切换 CURRENT 指针
                gen = materialize_new_gen(db_path_val, copy_current=incremental)
                try:
                    if incremental:
                        upsert_csv_to_ladybug(
                            output, str(gen), buffer_pool_size=bp, max_db_size=maxdb
                        )
                    else:
                        import_csv_to_ladybug(
                            output, str(gen), buffer_pool_size=bp, max_db_size=maxdb
                        )
                    switch_generation(db_path_val, gen)
                except BaseException:
                    # 未切换的新代清理，旧版保持完整可读
                    with contextlib.suppress(OSError):
                        Path(gen).unlink(missing_ok=True)
                    raise
                gc_generations(db_path_val)
            if incremental:
                print("✓ Ladybug 数据已更新")
            else:
                print("✓ Ladybug 数据已重建")
        except (GovioLockError, GovioLockFatal):
            raise
        except Exception as e:
            print(f"❌ 导入 Ladybug 失败: {e}")
            return False
    else:
        print("提示: 未配置 graph backend，跳过图数据更新")
    return True


def _clear_graph(
    *, lock_wait: float | None = None, lock_fail_fast: bool = False
) -> bool:
    """清空图数据库。返回是否成功。"""
    graph_config = ConfigManager().load()
    graph = graph_config.get("graph") or {}
    backend = graph.get("backend")

    if backend == "falkordb":
        from govio.graph.falkordb_loader import delete_falkordb_graph

        falkordb_cfg = graph.get("falkordb", {})
        host = falkordb_cfg.get("host", "localhost")
        port = falkordb_cfg.get("port", 6379)
        graph_name = falkordb_cfg.get("graph", "ontology")
        try:
            delete_falkordb_graph(host, port, graph_name)
            print(f"✓ FalkorDB 图 '{graph_name}' 已删除")
        except Exception as e:
            print(f"❌ 删除 FalkorDB 图失败: {e}")
            return False
    elif backend == "ladybug":
        ladybug_cfg = graph.get("ladybug", {})
        db_path_val = ladybug_cfg.get("db_path")
        if not db_path_val:
            print("❌ Ladybug 配置缺少 db_path")
            return False
        db_file = Path(db_path_val)
        had_data = db_file.exists() or current_pointer_path(db_path_val).exists()
        with _ladybug_write_lock(db_path_val, lock_wait, lock_fail_fast):
            delete_generations(db_path_val)
        if had_data:
            print(f"✓ Ladybug 数据库已删除: {db_path_val}")
        else:
            print("提示: Ladybug 数据库文件不存在，无需删除")
    else:
        print("提示: 未配置 graph backend，跳过")
    return True


def _write_import_report(output: Path, graph_mode: str, report_arg: str | None) -> None:
    """生成并落盘校验报告，stdout 输出报告路径与校验结果。

    默认写入 <output>/import-report.json，`--report` 可指定别处。
    报告数据源为元数据仓储（A4 步骤 2）：先收编 --output 目录现状（手工/旧产物
    目录与仓储丢失重建的同一通道），再从 snapshot 出计数/校验、peek_changes
    只读增量，写报告成功后 take_changes 清零（失败不丢计数；import-delta.json
    机制已退役）。

    Args:
        output: 导入任务的 CSV 目录
        graph_mode: graph 更新模式（update / rebuild）
        report_arg: --report 指定的报告路径（缺省写入 output 目录）
    """
    graph_config = ConfigManager().load()
    backend = (graph_config.get("graph") or {}).get("backend") or "none"
    with MetadataRepository() as repo:
        repo.adopt_csv_dir(output)
        # 先 peek 后清零：写报告失败时增量计数不丢（PR#29 评审）
        changes = repo.peek_changes()
        report = build_import_report(
            repo.snapshot(), output, mode=graph_mode, backend=backend, changes=changes
        )
        path = Path(report_arg) if report_arg else output / REPORT_FILE
        write_import_report(report, path)
        repo.take_changes()
    print(f"\n✓ 校验报告已写入: {path}（校验结果: {report['summary']['status']}）")


def _generate_assets(assets_dir: Path) -> None:
    """生成 schema.md、name 索引、metrics_index.md 等 assets。"""
    print("\n正在生成 assets...")
    try:
        graph_config = ConfigManager().load()
        graph = graph_config.get("graph") or {}
        graph_obj = GraphFactory.create(graph)
        resolved = assets_dir.resolve()
        generator = AssetsGenerator(graph_obj, resolved)
        generator.generate_all()
        print(f"✓ Assets 已生成到: {resolved}")
    except (GovioLockError, GovioLockFatal):
        raise
    except Exception as e:
        print(f"❌ 生成 assets 失败: {e}")


# ---------------------------------------------------------------------------
# Step functions — 可独立调用的管线步骤
