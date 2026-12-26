"""图状态只读探测 —— 校验报告 `graph_state` 段计数与 `meta graph --only` 端点存在性检查。

- 计数：按 graphmodel 声明的实体标签逐类型统计（节点 `MATCH (n:<Label>)`、
  边 `MATCH ()-[r:<Type>]->()`），供 import-report.json 与图实际状态直接对账；
  `import_counts`（CSV 行数）与 `changes`（仓储会话增量）都不反映图内现状，
  只有这里的实测计数能回答「图里到底有没有这类边」。
- 端点存在性：`--only` 只导入部分边时不自动展开依赖，改为先校验所选边 CSV 的
  端点 node_id 在**现图**中存在（owner 2026-12-26 裁决：缺失即硬报错、图零改动）。

不可查（库文件缺失/连接失败/语法差异）时一律不抛异常：返回 `available: false` +
`reason`，调用方只降级报告、不影响退出码。

只读打开遵循并发契约（docs/specs/graph.md）：Ladybug 走 `LadybugGraph(read_only=True)`，
FalkorDB 用一次性客户端（不触发 GraphFactory 的 schema 刷新）。
"""

import contextlib
from collections.abc import Iterable, Mapping
from datetime import datetime
from typing import Any

from falkordb import FalkorDB

from ..graphmodel import edge_csv_files, node_csv_files
from .ladybug_graph import LadybugGraph

DEFAULT_BUFFER_POOL = 256 * 1024 * 1024
DEFAULT_MAX_DB_SIZE = 1 * 1024 * 1024 * 1024

# 端点 ID 分批查询上限（IN 列表长度，避免单语句参数过大）
BATCH_SIZE = 500

# graphmodel 声明的实体标签全集（节点标签 / 边类型，声明顺序）
NODE_LABELS: tuple[str, ...] = tuple(node_csv_files().values())
EDGE_TYPES: tuple[str, ...] = tuple(edge_csv_files().values())


def _query_time() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def graph_state_unavailable(
    reason: str, *, queried_at: str | None = None
) -> dict[str, Any]:
    """不可查的 graph_state 段（报告只降级，不抛异常、不改退出码）。"""
    return {
        "available": False,
        "queried_at": queried_at,
        "nodes": None,
        "edges": None,
        "reason": reason,
    }


def _error_state(exc: Exception) -> dict[str, Any]:
    return graph_state_unavailable(
        f"{type(exc).__name__}: {exc}", queried_at=_query_time()
    )


def _counted_state(
    nodes: Mapping[str, int], edges: Mapping[str, int]
) -> dict[str, Any]:
    """实测计数段：只含 graphmodel 声明的实体（图中不存在的类型计 0）。"""
    return {
        "available": True,
        "queried_at": _query_time(),
        "nodes": {label: int(nodes.get(label, 0)) for label in NODE_LABELS},
        "edges": {edge_type: int(edges.get(edge_type, 0)) for edge_type in EDGE_TYPES},
        "reason": None,
    }


# ---------------------------------------------------------------------------
# 类型计数
# ---------------------------------------------------------------------------


def ladybug_graph_state(
    db_path: str,
    *,
    buffer_pool_size: int = DEFAULT_BUFFER_POOL,
    max_db_size: int = DEFAULT_MAX_DB_SIZE,
) -> dict[str, Any]:
    """Ladybug 实测计数：两语句聚合（label(n) / label(r)），不存在的类型计 0。

    Args:
        db_path: 实际库文件路径（代际切换后传新代路径，见 graph_ops）
    """
    try:
        reader = LadybugGraph(
            db_path,
            buffer_pool_size=buffer_pool_size,
            max_db_size=max_db_size,
            read_only=True,
        )
        try:
            nodes = {
                str(row[0]): int(row[1])
                for row in reader.query(
                    "MATCH (n) RETURN label(n) AS label, count(n) AS total"
                )
            }
            edges = {
                str(row[0]): int(row[1])
                for row in reader.query(
                    "MATCH ()-[r]->() RETURN label(r) AS label, count(r) AS total"
                )
            }
        finally:
            # LadybugGraph 不持生命周期接口，底层连接需显式释放（否则库文件被本进程占住）
            with contextlib.suppress(Exception):
                reader.conn.close()
    except Exception as e:
        return _error_state(e)
    return _counted_state(nodes, edges)


def falkordb_graph_state(host: str, port: int, graph_name: str) -> dict[str, Any]:
    """FalkorDB 实测计数：逐类型 `MATCH ... RETURN count(...)`（schema-less，缺失类型计 0）。"""
    try:
        graph = FalkorDB(host=host, port=port).select_graph(graph_name)
        nodes = {
            label: _falkordb_count(graph, f"MATCH (n:{label}) RETURN count(n)")
            for label in NODE_LABELS
        }
        edges = {
            edge_type: _falkordb_count(
                graph, f"MATCH ()-[r:{edge_type}]->() RETURN count(r)"
            )
            for edge_type in EDGE_TYPES
        }
    except Exception as e:
        return _error_state(e)
    return _counted_state(nodes, edges)


def _falkordb_count(graph, query: str) -> int:
    result = graph.query(query).result_set
    return int(result[0][0]) if result else 0


# ---------------------------------------------------------------------------
# 端点 node_id 存在性（--only 端点完整性校验 / backend=none 的 CSV 回退）
# ---------------------------------------------------------------------------


def ladybug_node_ids(
    db_path: str,
    required: Mapping[str, Iterable[str]],
    *,
    buffer_pool_size: int = DEFAULT_BUFFER_POOL,
    max_db_size: int = DEFAULT_MAX_DB_SIZE,
) -> dict[str, set[str]]:
    """现图中各标签下存在的 node_id（只读；未建表的标签按空集处理）。

    Args:
        db_path: 配置的库文件路径（经 CURRENT 指针解析当前代）
        required: {节点标签: 待查 node_id}

    Returns:
        {节点标签: 图中存在的 node_id 集合}
    """
    reader = LadybugGraph(
        db_path,
        buffer_pool_size=buffer_pool_size,
        max_db_size=max_db_size,
        read_only=True,
    )
    try:
        # 先取现有表名：未建表的标签直接按空集处理，避免 Binder「Table ... does not exist」
        existing_tables = {
            str(row[1]) for row in reader.query("CALL SHOW_TABLES() RETURN *")
        }
        found: dict[str, set[str]] = {}
        for label, ids in required.items():
            wanted = sorted(str(i) for i in ids)
            present: set[str] = set()
            if label in existing_tables:
                for start in range(0, len(wanted), BATCH_SIZE):
                    rows = reader.query(
                        f"MATCH (n:`{label}`) WHERE n.id IN $ids RETURN n.id",
                        {"ids": wanted[start : start + BATCH_SIZE]},
                    )
                    present.update(
                        str(row[0]) for row in rows if row and row[0] is not None
                    )
            found[label] = present
        return found
    finally:
        with contextlib.suppress(Exception):
            reader.conn.close()


def falkordb_node_ids(
    host: str, port: int, graph_name: str, required: Mapping[str, Iterable[str]]
) -> dict[str, set[str]]:
    """现图中各标签下存在的 node_id（两段探测：属性 `` `:ID(<Label>)` `` → 回退 `id(n)`）。

    FalkorDB 的 node_id 落地口径存疑（docs/specs/graph.md）：upsert 路径按属性
    `` `:ID(<Label>)` `` 写入；但 bulk 路径（`falkordb-bulk-loader --nodes-with-label`）
    的 `` `:ID(...)` `` 只是 CSV 标识列、不落为图属性（见 metadata/caliber.py 对
    `:ID(...)` 非图库属性的判定）。故逐标签先按属性查，**查询异常或返回空集时回退
    `id(n)`（FalkorDB 原生节点 id）**；两条都拿不到返回空集，端点门按「缺失」退 1
    （安全侧：宁可失败也不放行写入）。

    回退必须被执行到：否则 `--mode rebuild`（bulk）之后跑 `--only` 会因口径误判
    把全部端点报成缺失。本机无 FalkorDB 服务，此路径未做真机 e2e。

    Args:
        required: {节点标签: 待查 node_id}

    Returns:
        {节点标签: 图中存在的 node_id 集合}
    """
    graph = FalkorDB(host=host, port=port).select_graph(graph_name)
    found: dict[str, set[str]] = {}
    for label, ids in required.items():
        wanted = sorted(str(i) for i in ids)
        present = _falkordb_property_node_ids(graph, label, wanted)
        if not present:
            present = _falkordb_native_node_ids(graph, label, wanted)
        found[label] = present
    return found


def _falkordb_property_node_ids(graph, label: str, wanted: list[str]) -> set[str]:
    """按属性 `` `:ID(<Label>)` `` 查存在集（upsert 路径口径）；查询失败按空集（触发回退）。"""
    prop = f":ID({label})"
    present: set[str] = set()
    for start in range(0, len(wanted), BATCH_SIZE):
        try:
            result = graph.query(
                f"MATCH (n:{label}) WHERE n.`{prop}` IN $ids RETURN n.`{prop}`",
                {"ids": wanted[start : start + BATCH_SIZE]},
            ).result_set
        except Exception:
            # 属性查询不可用（语法差异/属性不存在）→ 整体按空集，交给 id(n) 回退
            return set()
        present.update(str(row[0]) for row in result if row and row[0] is not None)
    return present


def _falkordb_native_node_ids(graph, label: str, wanted: list[str]) -> set[str]:
    """按 FalkorDB 原生 `id(n)` 查存在集（bulk 路径口径）；查询失败按空集。"""
    present: set[str] = set()
    for start in range(0, len(wanted), BATCH_SIZE):
        try:
            result = graph.query(
                f"MATCH (n:{label}) WHERE id(n) IN $ids RETURN id(n)",
                {"ids": wanted[start : start + BATCH_SIZE]},
            ).result_set
        except Exception:
            return set()
        present.update(str(row[0]) for row in result if row and row[0] is not None)
    return present
