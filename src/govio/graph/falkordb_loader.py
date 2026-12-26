"""FalkorDB CSV loading utilities — bulk import and incremental upsert."""

import json
import os
import subprocess
import sys
from collections.abc import Collection
from pathlib import Path

from falkordb import FalkorDB

from ..graphmodel import (
    edge_csv_files,
    node_csv_files,
    parse_edge_csv,
    parse_node_csv,
)


def delete_falkordb_graph(host: str, port: int, graph_name: str) -> None:
    """删除 FalkorDB 中的图（如果存在）"""
    try:
        client = FalkorDB(host=host, port=port)
        client.execute_command("DEL", graph_name)
        print(f"已删除现有图: {graph_name}")
    except Exception:
        pass


def import_csv_to_falkordb(
    csv_dir: Path, host: str, port: int, graph_name: str
) -> None:
    """使用 falkordb-bulk-insert 将 CSV 导入 FalkorDB（删除旧图后全量插入）"""
    csv_path = Path(csv_dir)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV 目录不存在: {csv_path}")

    print("\n正在检查并清理已有数据...")
    delete_falkordb_graph(host, port, graph_name)

    node_files = [
        ("PhysicalTable", csv_path / "PhysicalTable.csv"),
        ("Col", csv_path / "Col.csv"),
        ("Datasource", csv_path / "Datasource.csv"),
        ("Standard", csv_path / "Standard.csv"),
        ("Metric", csv_path / "Metric.csv"),
        ("Dimension", csv_path / "Dimension.csv"),
    ]

    relation_files = [
        ("HAS_COLUMN", csv_path / "HAS_COLUMN.csv"),
        ("OWNS", csv_path / "OWNS.csv"),
    ]

    extra_rel_file = csv_path / "RELATES_TO.csv"
    if extra_rel_file.exists():
        relation_files.append(("RELATES_TO", extra_rel_file))

    metric_rel_files = [
        ("USES_TABLE", csv_path / "USES_TABLE.csv"),
        ("REFERS_COLUMN", csv_path / "REFERS_COLUMN.csv"),
        ("DERIVED_FROM", csv_path / "DERIVED_FROM.csv"),
        ("DIMENSION_USED", csv_path / "DIMENSION_USED.csv"),
        ("SUPERSEDES", csv_path / "SUPERSEDES.csv"),
    ]
    for rel_type, filepath in metric_rel_files:
        if filepath.exists():
            relation_files.append((rel_type, filepath))

    cmd = [sys.executable, "-m", "falkordb_bulk_loader.bulk_insert", graph_name]

    for label, filepath in node_files:
        if filepath.exists():
            cmd.extend(["--nodes-with-label", label, str(filepath)])

    for rel_type, filepath in relation_files:
        if filepath.exists():
            cmd.extend(["--relations-with-type", rel_type, str(filepath)])

    server_url = f"redis://{host}:{port}"
    cmd.extend(["--server-url", server_url])

    print(f"\n正在执行: {' '.join(cmd)}")

    env = {**os.environ, "PYTHONUTF8": "1"}
    result = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)

    if result.returncode != 0:
        raise RuntimeError(f"falkordb-bulk-insert 失败: {result.stderr}")

    print(result.stdout)
    print("CSV 数据已导入 FalkorDB")


# --- Incremental upsert via direct Cypher ---

_BATCH_SIZE = 500

# CSV -> 节点标签 / 关系类型映射（元模型派生，与 ladybug_loader 一致）
_NODE_CSVS = node_csv_files()
_EDGE_CSVS = edge_csv_files()


def _build_node_merge_query(label: str, prop_cols: list[str]) -> str:
    """Build: MERGE (n:Label {`prop0`: row[0], `prop1`: row[1], ...})"""
    props = ", ".join(f"`{col}`: row[{i}]" for i, col in enumerate(prop_cols))
    return f"MERGE (n:{label} {{{props}}})"


def _build_edge_merge_query(
    src_label: str, dst_label: str, rel_type: str, prop_cols: list[str]
) -> str:
    """Build: MATCH (a:Src),(b:Dst) WHERE a.`:ID(Src)`=row[0] AND b.`:ID(Dst)`=row[1] MERGE (a)-[r:TYPE]->(b) [SET ...]"""
    base = (
        f"MATCH (a:{src_label}), (b:{dst_label}) "
        f"WHERE a.`:ID({src_label})` = row[0] AND b.`:ID({dst_label})` = row[1] "
        f"MERGE (a)-[r:{rel_type}]->(b)"
    )
    if prop_cols:
        sets = ", ".join(f"r.`{col}` = row[{i + 2}]" for i, col in enumerate(prop_cols))
        return f"{base} SET {sets}"
    return base


def _execute_batch(graph, query: str, rows: list[list]) -> int:
    """Execute a single batch: CYPHER rows=[...] UNWIND $rows AS row <query>"""
    rows_json = json.dumps(rows, ensure_ascii=False)
    command = f"CYPHER rows={rows_json} UNWIND $rows AS row {query}"
    result = graph.query(command)
    return result.nodes_created + result.relationships_created + result.properties_set


def upsert_csv_to_falkordb(
    csv_dir: Path,
    host: str,
    port: int,
    graph_name: str,
    only_entities: Collection[str] | None = None,
) -> None:
    """Incremental upsert via direct Cypher MERGE (batch 500 rows).

    Args:
        only_entities: 只写入这些实体（节点标签/边类型）；None = 全量（既有行为）
    """
    csv_path = Path(csv_dir)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV 目录不存在: {csv_path}")
    selected = None if only_entities is None else set(only_entities)

    print(f"\n正在增量更新 FalkorDB ({host}:{port}/{graph_name})...")
    client = FalkorDB(host=host, port=port)
    graph = client.select_graph(graph_name)

    # Node CSVs
    for filename, label in _NODE_CSVS.items():
        if selected is not None and label not in selected:
            continue
        filepath = csv_path / filename
        if not filepath.exists():
            continue
        try:
            parsed = parse_node_csv(filepath)
        except ValueError:
            # 表头无可识别 ID 列：与旧版静默跳过一致（FRD §3 容错统一差异说明）
            continue
        df = parsed.df
        prop_cols = list(df.columns)
        query = _build_node_merge_query(label, prop_cols)
        print(f"  {filename}: {query}")
        total = 0
        for start in range(0, len(df), _BATCH_SIZE):
            batch = df.iloc[start : start + _BATCH_SIZE].values.tolist()
            total += _execute_batch(graph, query, batch)
        print(f"    {len(df)} rows, {total} effects")

    # Edge CSVs
    for filename, rel_type in _EDGE_CSVS.items():
        if selected is not None and rel_type not in selected:
            continue
        filepath = csv_path / filename
        if not filepath.exists():
            continue
        try:
            parsed = parse_edge_csv(filepath)
        except ValueError:
            # 表头无可识别端点列：与旧版静默跳过一致（FRD §3 容错统一差异说明）
            continue
        df = parsed.df
        src_label = parsed.source_type
        dst_label = parsed.target_type
        prop_cols = list(parsed.prop_cols)
        query = _build_edge_merge_query(src_label, dst_label, rel_type, prop_cols)
        print(f"  {filename}: {query}")
        total = 0
        for start in range(0, len(df), _BATCH_SIZE):
            batch = df.iloc[start : start + _BATCH_SIZE].values.tolist()
            total += _execute_batch(graph, query, batch)
        print(f"    {len(df)} rows, {total} effects")

    print("FalkorDB 增量更新完成")
