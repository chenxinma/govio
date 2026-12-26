"""图与 assets 操作 —— `meta graph` / `meta import-schema` 的后端装载步骤

按配置的 graph backend（falkordb / ladybug）把 CSV 装载进图库，
并在成功后生成 assets 与导入校验报告。CSV→图库由 `govio.graph` 各 loader 负责。

Ladybug 写入采用 copy-on-write + CURRENT 代际指针（ladybug_generation），
读者任意时刻见完整旧版或完整新版。

`meta graph --only <Entity,...>` 只刷所选实体（增量模式）：写图前先校验边 CSV 的端点
node_id 在现图存在（缺失即硬报错、图零改动，owner 2026-12-26 裁决），写图后回填
实测 `graph_state` 计数供报告对账；部分刷写不重生成 assets（assets 反映全量会误导）。
"""

import contextlib
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from govio.core.assets_generator import AssetsGenerator
from govio.core.graph_factory import GraphFactory
from govio.errors import GovioLockError, GovioLockFatal
from govio.graph.falkordb_loader import import_csv_to_falkordb, upsert_csv_to_falkordb
from govio.graph.graph_state import (
    DEFAULT_BUFFER_POOL,
    DEFAULT_MAX_DB_SIZE,
    falkordb_graph_state,
    falkordb_node_ids,
    graph_state_unavailable,
    ladybug_graph_state,
    ladybug_node_ids,
)
from govio.graph.ladybug_generation import (
    current_pointer_path,
    delete_generations,
    gc_generations,
    materialize_new_gen,
    switch_generation,
)
from govio.graph.ladybug_loader import import_csv_to_ladybug, upsert_csv_to_ladybug
from govio.graphmodel import (
    edge_csv_files,
    node_csv_files,
    parse_edge_csv,
    parse_node_csv,
)
from govio.locks import DEFAULT_LOCK_TIMEOUT, advisory_lock
from govio.metadata.import_report import (
    REPORT_FILE,
    build_import_report,
    write_import_report,
)
from govio.metadata.repository import MetadataRepository

from ..config import ConfigManager

# `--only` 端点校验最多列出的缺失样例数
MAX_MISSING_ENDPOINT_EXAMPLES = 5


def _ladybug_write_lock(db_path: str, lock_wait: float | None, lock_fail_fast: bool):
    """Ladybug 图写入的 advisory 锁（写者串行化，退出码 5 契约）"""
    return advisory_lock(
        f"{db_path}.lock",
        timeout=DEFAULT_LOCK_TIMEOUT if lock_wait is None else lock_wait,
        fail_fast=lock_fail_fast,
    )


# ---------------------------------------------------------------------------
# `--only` 端点完整性校验（图零写入的前置门）
# ---------------------------------------------------------------------------


def _edge_endpoint_requirements(
    csv_dir: Path, only: Sequence[str]
) -> dict[str, set[str]]:
    """`--only` 所选边 CSV 的端点需求：{节点标签: {node_id}}。

    标签/端点列取自 CSV 表头（与 loader 同口径，表头不规范时抛 `ValueError`），
    不在所选实体的 CSV 不读。
    """
    selected = set(only)
    required: dict[str, set[str]] = {}
    for filename, edge_type in edge_csv_files().items():
        if edge_type not in selected:
            continue
        filepath = csv_dir / filename
        if not filepath.exists():
            continue
        parsed = parse_edge_csv(filepath)
        for col, label in (
            (parsed.start_col, parsed.source_type),
            (parsed.end_col, parsed.target_type),
        ):
            ids = {str(v).strip() for v in parsed.df[col] if str(v).strip()}
            if ids:
                required.setdefault(label, set()).update(ids)
    return required


def _csv_node_ids(
    csv_dir: Path, required: Mapping[str, set[str]]
) -> dict[str, set[str]]:
    """回退口径（backend=none/图不可查）：output 目录对应节点 CSV 的 ID 集合。"""
    node_files = {label: filename for filename, label in node_csv_files().items()}
    found: dict[str, set[str]] = {}
    for label in required:
        filename = node_files.get(label)
        filepath = csv_dir / filename if filename else None
        if filepath is None or not filepath.exists():
            found[label] = set()
            continue
        parsed = parse_node_csv(filepath)
        found[label] = {
            str(v).strip() for v in parsed.df[parsed.id_col] if str(v).strip()
        }
    return found


def _existing_node_ids(
    csv_dir: Path,
    required: Mapping[str, set[str]],
    backend: str | None,
    graph_config: Mapping[str, Any],
) -> dict[str, set[str]] | None:
    """端点 node_id 在现图（ladybug/falkordb）或 output 节点 CSV（backend=none）中的存在集。

    Returns:
        {节点标签: 存在集}；`None` = 图侧探测不可靠（FalkorDB 节点 ID 口径不匹配），
        调用方不得按空集当成「端点全缺失」
    """
    if backend == "ladybug":
        cfg = graph_config.get("ladybug") or {}
        return ladybug_node_ids(
            cfg["db_path"],
            required,
            buffer_pool_size=cfg.get("buffer_pool_size", DEFAULT_BUFFER_POOL),
            max_db_size=cfg.get("max_db_size", DEFAULT_MAX_DB_SIZE),
        )
    if backend == "falkordb":
        cfg = graph_config.get("falkordb") or {}
        return falkordb_node_ids(
            cfg.get("host", "localhost"),
            cfg.get("port", 6379),
            cfg.get("graph", "ontology"),
            required,
        )
    return _csv_node_ids(csv_dir, required)


def _verify_only_endpoints(
    csv_dir: Path,
    only: Sequence[str],
    backend: str | None,
    graph_config: Mapping[str, Any],
) -> tuple[int, list[str]] | None:
    """校验 `--only` 所选边的端点 node_id 存在（不展开依赖，owner 裁决）。

    Returns:
        (缺失端点 node_id 总数, 最多 MAX_MISSING_ENDPOINT_EXAMPLES 条示例)；
        `None` = 无法可靠校验（原图侧探测不可靠）
    """
    required = _edge_endpoint_requirements(csv_dir, only)
    if not required:
        return 0, []
    existing = _existing_node_ids(csv_dir, required, backend, graph_config)
    if existing is None:
        return None
    total = 0
    examples: list[str] = []
    for label, ids in required.items():
        absent = sorted(ids - existing.get(label, set()))
        total += len(absent)
        for node_id in absent:
            if len(examples) < MAX_MISSING_ENDPOINT_EXAMPLES:
                examples.append(f"{label}: {node_id}")
    return total, examples


def _check_only_endpoints(
    csv_dir: Path,
    only: Sequence[str],
    backend: str | None,
    graph_config: Mapping[str, Any],
) -> bool:
    """`--only` 端点门：缺失/无法校验则 stderr 报错并返回 False（调用方须在写图前中止）。"""
    verified = _verify_only_endpoints(csv_dir, only, backend, graph_config)
    if verified is None:
        # 与「端点缺失」分开报：图侧口径不匹配时端点一个也认不出来，报缺失会误导
        print(
            "❌ --only 端点校验失败：无法在现图中可靠校验端点 node_id"
            "（FalkorDB 节点 ID 口径不匹配或图不可查），图未做任何改动。"
            "请先不带 --only 跑一次全量 meta graph 重建图；若仍失败，检查 FalkorDB 版本"
            "是否把 `:ID(<Label>)` 落为节点属性（bulk 与 upsert 两条写图路径同口径）",
            file=sys.stderr,
        )
        return False
    total, examples = verified
    if not total:
        return True
    scope = "现图" if backend in ("ladybug", "falkordb") else "CSV 目录"
    print(
        f"❌ --only 端点校验失败：{total} 个端点 node_id 在{scope}中不存在"
        f"（示例: {'；'.join(examples)}）；图未做任何改动。"
        "请先不带 --only 跑一次全量 meta graph 把这些节点写入后重试",
        file=sys.stderr,
    )
    return False


def _record_graph_state(
    report_state: dict[str, Any] | None, state: dict[str, Any]
) -> None:
    """把写图后实测的图状态回填给调用方（供校验报告 `graph_state` 段）。"""
    if report_state is not None:
        report_state["graph_state"] = state


def _update_graph(
    output: Path,
    graph_mode: str,
    *,
    lock_wait: float | None = None,
    lock_fail_fast: bool = False,
    only: Sequence[str] | None = None,
    report_state: dict[str, Any] | None = None,
) -> bool:
    """更新图数据库。返回是否成功。

    Args:
        output: CSV 目录
        graph_mode: update（增量）/ rebuild（全量重建）/ clear
        only: 只写入的实体名（节点标签/边类型，CSV 文件对应）；None = 全量
            （不在所选实体的 CSV 不读不写，未选中实体在图里自然保留）
        report_state: 回填 `{"graph_state": ...}`（写图后实测计数）
    """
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
            if only and not _check_only_endpoints(output, only, backend, graph):
                return False
            if incremental:
                upsert_csv_to_falkordb(
                    output, host, port, graph_name, only_entities=only
                )
                print("✓ FalkorDB 数据已更新")
            else:
                import_csv_to_falkordb(output, host, port, graph_name)
                print("✓ FalkorDB 数据已重建")
            _record_graph_state(
                report_state, falkordb_graph_state(host, port, graph_name)
            )
        except Exception as e:
            print(f"❌ 导入 FalkorDB 失败: {e}")
            return False
    elif backend == "ladybug":
        ladybug_cfg = graph.get("ladybug", {})
        db_path_val = ladybug_cfg.get("db_path")
        bp = ladybug_cfg.get("buffer_pool_size", DEFAULT_BUFFER_POOL)
        maxdb = ladybug_cfg.get("max_db_size", DEFAULT_MAX_DB_SIZE)
        if not db_path_val:
            print("❌ Ladybug 配置缺少 db_path，跳过图数据更新")
            return False
        try:
            with _ladybug_write_lock(db_path_val, lock_wait, lock_fail_fast):
                # 端点门先于代际复制：校验不过则图文件一字未动
                if only and not _check_only_endpoints(output, only, backend, graph):
                    return False
                # copy-on-write：新代上写入，成功后原子切换 CURRENT 指针
                gen = materialize_new_gen(db_path_val, copy_current=incremental)
                try:
                    if incremental:
                        upsert_csv_to_ladybug(
                            output,
                            str(gen),
                            buffer_pool_size=bp,
                            max_db_size=maxdb,
                            only_entities=only,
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
                # 锁内、切换后按新代路径实测：此后的读者也只见新代
                _record_graph_state(
                    report_state,
                    ladybug_graph_state(
                        str(gen), buffer_pool_size=bp, max_db_size=maxdb
                    ),
                )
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
        if only and not _check_only_endpoints(output, only, backend, graph):
            return False
        print("提示: 未配置 graph backend，跳过图数据更新")
        _record_graph_state(
            report_state,
            graph_state_unavailable(
                "未配置 graph backend（backend=none），无法查询图状态"
            ),
        )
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


def _write_import_report(
    output: Path,
    graph_mode: str,
    report_arg: str | None,
    *,
    only: Sequence[str] | None = None,
    graph_state: dict[str, Any] | None = None,
) -> None:
    """生成并落盘校验报告，stdout 输出报告路径与校验结果。

    默认写入 <output>/import-report.json，`--report` 可指定别处。
    报告数据源为元数据仓储（A4 步骤 2）：先收编 --output 目录现状（手工/旧产物
    目录与仓储丢失重建的同一通道），再从 snapshot 出计数/校验、peek_changes
    只读增量，写报告成功后 take_changes 清零（失败不丢计数；import-delta.json
    机制已退役）。`applied` 例外：它由 `build_import_report` 按本轮交给 loader
    的 `--output` 目录现读现算（不用 snapshot，仓储全局持久会让共享仓储/多目录
    时虚报）。

    Args:
        output: 导入任务的 CSV 目录
        graph_mode: graph 更新模式（update / rebuild）
        report_arg: --report 指定的报告路径（缺省写入 output 目录）
        only: `--only` 所选实体名；只影响 applied 统计范围与 changes 的订阅范围
            （未选中实体的会话增量不取走，留给下一次完整报告）
        graph_state: `_update_graph` 回填的写图后实测计数；None = 未查询
    """
    graph_config = ConfigManager().load()
    backend = (graph_config.get("graph") or {}).get("backend") or "none"
    with MetadataRepository() as repo:
        repo.adopt_csv_dir(output)
        # 先 peek 后清零：写报告失败时增量计数不丢（PR#29 评审）
        changes = repo.peek_changes(only)
        report = build_import_report(
            repo.snapshot(),
            output,
            mode=graph_mode,
            backend=backend,
            changes=changes,
            graph_state=graph_state,
            only=only,
        )
        path = Path(report_arg) if report_arg else output / REPORT_FILE
        write_import_report(report, path)
        repo.take_changes(only)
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
