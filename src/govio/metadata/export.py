"""TDS 元数据导出编排（老路径 CLI）

一条 TDS 管线跑完「表/列 -> 数据源 -> 标准 -> 关系 -> 指标」，产出与
`govio-cli meta` 分步导出同一套 CSV 契约（节点 CSV 含确定性 node_id，边 CSV 用
`[:START_ID(...) / :END_ID(...)]` 表头），并在结束时打印 falkordb-bulk-insert
复现命令。分步导出的 CLI 侧编排在 `govio.cli.meta`，本模块只负责「导出编排」
这一类职责，推荐入口见 `recommend_entry.py`。
"""

from pathlib import Path

import pandas as pd

from .database import TDSLoader
from .datasource import DatasourceLoader, build_owns_edges, filter_frames
from .metric import MetricLoader, _remap_metric_edges
from .node_id import assign_node_ids, write_node_csv
from .relationship import load_relationships
from .standard import StandardLoader


def make_csv(
    output: Path,
    db: str,
    workspace_uuid: str,
    datasource_file: str,
    relationship_file: str | None = None,
    metric_file: str | None = None,
):
    ds_loader = DatasourceLoader(datasource_file)
    ds_map = ds_loader.datasource_map()
    db_loader = TDSLoader(db, workspace_uuid, ds_loader.all_schemas(), ds_map)
    std_loader = StandardLoader(db, workspace_uuid, ds_map)

    df_tables = db_loader.PhysicalTable
    df_columns = db_loader.Col
    df_tables, df_columns = filter_frames(
        df_tables, df_columns, ds_loader.matches_table
    )
    df_datasources = ds_loader.Datasource
    df_stds = std_loader.Standard

    df_tables = df_tables.reset_index(drop=True)
    df_columns = df_columns.reset_index(drop=True)
    df_datasources = df_datasources.reset_index(drop=True)
    df_stds = df_stds.reset_index(drop=True)
    node_specs = (
        ("PhysicalTable", "full_table_name", df_tables),
        ("Col", "column", df_columns),
        ("Datasource", "datasource_name", df_datasources),
        ("Standard", "standard_id", df_stds),
    )
    for node_type, key_col, df in node_specs:
        assign_node_ids(df, node_type, key_col)

    files = []

    for node_type, _key_col, df in node_specs:
        csv_path = output / f"{node_type}.csv"
        write_node_csv(df, csv_path, node_type)
        files.append("-n " + str(csv_path))

    df_has_column = pd.merge(
        df_tables[["full_table_name", "node_id"]].rename(
            columns={"node_id": ":START_ID(PhysicalTable)"}
        ),
        df_columns[["full_table_name", "node_id"]].rename(
            columns={"node_id": ":END_ID(Col)"}
        ),
        on="full_table_name",
        how="inner",
    )[[":START_ID(PhysicalTable)", ":END_ID(Col)"]]
    df_has_column.to_csv(output / "HAS_COLUMN.csv", index=False)
    files.append("-r " + str(output / "HAS_COLUMN.csv"))

    df_owns = build_owns_edges(df_datasources, df_tables, ds_map)
    df_owns.to_csv(output / "OWNS.csv", index=False)
    files.append("-r " + str(output / "OWNS.csv"))

    if relationship_file:
        try:
            df_relates_to = load_relationships(relationship_file, df_tables, df_columns)
            table_idx_to_id = df_tables["node_id"].tolist()
            if not df_relates_to.empty:
                df_relates_to["source"] = [
                    table_idx_to_id[i] for i in df_relates_to["source"]
                ]
                df_relates_to["target"] = [
                    table_idx_to_id[i] for i in df_relates_to["target"]
                ]
            df_relates_to.to_csv(
                output / "RELATES_TO.csv",
                index=False,
                header=[
                    ":START_ID(PhysicalTable)",
                    ":END_ID(PhysicalTable)",
                    "relationship_type",
                    "description",
                    "source_columns",
                    "target_columns",
                ],
            )
            files.append("-r " + str(output / "RELATES_TO.csv"))
            print(f"成功生成 RELATES_TO.csv，包含 {len(df_relates_to)} 个关系")
        except Exception as e:
            print(f"警告: 无法加载关系文件: {e}")

    if metric_file:
        try:
            metric_loader = MetricLoader(metric_file, df_tables, df_columns)
            df_metrics = metric_loader.Metric.reset_index(drop=True)
            df_dimensions = metric_loader.Dimension.reset_index(drop=True)

            assign_node_ids(df_metrics, "Metric", "code")
            assign_node_ids(df_dimensions, "Dimension", "code")

            write_node_csv(df_metrics, output / "Metric.csv", "Metric")
            files.append("-n " + str(output / "Metric.csv"))

            write_node_csv(df_dimensions, output / "Dimension.csv", "Dimension")
            files.append("-n " + str(output / "Dimension.csv"))

            metric_idx_to_id = df_metrics["node_id"].tolist()
            dim_idx_to_id = df_dimensions["node_id"].tolist()
            table_idx_to_id = df_tables["node_id"].tolist()
            col_idx_to_id = df_columns["node_id"].tolist()

            edge_frames = _remap_metric_edges(
                metric_loader,
                table_idx_to_id,
                col_idx_to_id,
                metric_idx_to_id,
                dim_idx_to_id,
            )
            for edge_type, edge in edge_frames.items():
                edge.to_csv(output / f"{edge_type}.csv", index=False)
                files.append("-r " + str(output / f"{edge_type}.csv"))

            print(
                f"成功生成指标数据：{len(df_metrics)} 个指标, "
                f"{len(df_dimensions)} 个维度"
            )
        except Exception as e:
            print(f"警告: 无法加载指标定义文件: {e}")

    s = f"falkordb-bulk-insert {{GRAPH}} {'  '.join(files)}"
    print("Bulk insert usage:")
    print(s)
