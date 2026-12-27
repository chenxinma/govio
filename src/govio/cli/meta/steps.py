"""导出步骤（step_*）—— 每种元数据域的「读源 → 赋 ID → 合并落盘」管线

每个步骤只做一件事：读取上游数据、生成确定性 node_id、通过仓储 `diff`/`apply`
幂等落库并 `export_csv` 导出 CSV，并打印用户可读的进度。CLI 参数校验与退出码在
`commands.py`，本模块以「返回 None/False 表示失败」的方式把退出决策交给调用方。
"""

import sys
from pathlib import Path

import pandas as pd
from sqlalchemy.engine import URL

from govio.metadata.database import TDSLoader
from govio.metadata.datasource import (
    DatasourceLoader,
    build_owns_edges,
    filter_frames,
    make_datasource_def,
)
from govio.metadata.metric import MetricLoader
from govio.metadata.node_id import assign_node_ids
from govio.metadata.relationship import RelationshipValidationError, load_relationships
from govio.metadata.repository import IngestViolationError, MetadataRepository
from govio.metadata.standard import StandardLoader

from .common import _build_metadata_loader, _describe_duckdb_schemas
from .constants import SOURCE_LABELS

# 0 有效关系时 stderr 最多列出的原因条数（超出只报总数，避免刷屏）
MAX_REPORTED_REASONS = 5


def step_meta_export(
    output: Path,
    source: str,
    db_path: str | URL = "",
    db_display: str = "",
    schemas: list[str] | None = None,
    datasource_name: str = "",
    datasource_file: str = "",
    kundb: str = "",
    workspace_uuid: str = "",
    repo: MetadataRepository | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """步骤：导出元数据（Datasource, PhysicalTable, Col, HAS_COLUMN, OWNS）。

    单次运行覆盖一种信息来源（TDS 或一个实际数据源：DuckDB / MySQL / PostgreSQL / Trino）。
    db_path 语义随 source 变化：duckdb 为文件路径（str），mysql / postgres / trino 为
    连接目标——meta meta 传用户字符串（str），import-schema 传已回填密码的 SQLAlchemy
    URL 对象（URL，消除拼→拆往返）。db_path 是**连接目标**（mysql 等含明文密码），
    只进加载器，不进任何用户可见消息（URL 对象 str/repr 自动打码）。
    db_display 是**脱敏展示名**（不含密码），是消息里唯一允许出现的目标标识
    （凭据纪律见 docs/tasks/N1-import-schema-all-sources/FRD.md §4）。

    Returns:
        (df_tables, df_columns) 或 None（出错时）
    """
    output.mkdir(parents=True, exist_ok=True)

    # 加载元数据
    if source == "tds":
        if not kundb:
            print("错误: TDS 模式需要指定 --kundb", file=sys.stderr)
            return None
        print("从 TDS 读取元数据...")
        try:
            ds_loader = DatasourceLoader(datasource_file)
        except Exception as e:
            print(f"❌ 无法加载数据源声明文件: {e}", file=sys.stderr)
            return None
        ds_map = ds_loader.datasource_map()
        tds_loader = TDSLoader(kundb, workspace_uuid, ds_loader.all_schemas(), ds_map)
        df_tables = tds_loader.PhysicalTable
        df_columns = tds_loader.Col
        df_tables, df_columns = filter_frames(
            df_tables, df_columns, ds_loader.matches_table
        )
        df_datasources = ds_loader.Datasource
    else:
        label = SOURCE_LABELS.get(source, source)
        db_desc = "文件路径" if source == "duckdb" else "连接 URL"
        if not db_path:
            print(f"错误: {label} 模式需要指定 --db（{db_desc}）", file=sys.stderr)
            return None
        if not datasource_name:
            print(f"错误: {label} 模式需要指定 --datasource", file=sys.stderr)
            return None
        print(f"从 {label} 读取元数据...")
        declared = None
        if datasource_file:
            try:
                ds_loader = DatasourceLoader(datasource_file)
                declared = ds_loader.get(datasource_name)
            except KeyError:
                print(
                    f"⚠ 声明文件中不存在 datasource '{datasource_name}'，"
                    "按 CLI 参数自动声明"
                )
            except Exception as e:
                print(f"❌ 无法加载数据源声明文件: {e}", file=sys.stderr)
                return None
        ds_def = make_datasource_def(datasource_name, source, schemas or [], declared)
        try:
            loader = _build_metadata_loader(
                source, db_path, schemas or [], datasource_name
            )
        except ValueError as e:
            print(f"❌ {e}", file=sys.stderr)
            return None
        try:
            df_tables = loader.PhysicalTable
            df_columns = loader.Col
        finally:
            loader.close()
        df_tables, df_columns = filter_frames(
            df_tables, df_columns, ds_def.matches_table
        )
        df_datasources = pd.DataFrame(
            [ds_def.to_row()],
            columns=["datasource_name", "comment", "source_type", "filter"],
        )
        ds_map = dict.fromkeys(ds_def.schemas, datasource_name)

    # 空结果守卫：schema 写错或源库为空时直接失败，不写任何 CSV
    # 消息只用脱敏展示名 db_display，不拼连接串 db_path（凭据纪律）
    if df_tables.empty:
        schema_desc = ", ".join(schemas) if schemas else "（未指定）"
        msg = f"❌ 未发现任何表: schema [{schema_desc}] 在元数据源中不存在或为空（未写入任何 CSV）"
        if source == "duckdb" and db_path:
            msg += (
                f"\n   {db_display or 'DuckDB 文件'} 可导入的 schema: "
                f"{_describe_duckdb_schemas(db_path)}"
            )
            msg += "\n   请确认 --schemas 后重试"
        print(msg, file=sys.stderr)
        return None

    # Assign IDs
    df_tables = df_tables.reset_index(drop=True)
    df_columns = df_columns.reset_index(drop=True)
    df_datasources = df_datasources.reset_index(drop=True)
    assign_node_ids(df_tables, "PhysicalTable", "full_table_name")
    assign_node_ids(df_columns, "Col", "column")
    assign_node_ids(df_datasources, "Datasource", "datasource_name")

    # A4 步骤 3：仓储为状态真源（先收编目录现状，兼容手工/旧产物），
    # CSV 由 export_csv 导出（falkordb-bulk-loader 需要文件）。
    # A5：Wave 1 原子批次——5 实体单 ChangeSet 一次 apply（同批部分失败不落半态）；
    # HAS_COLUMN/OWNS 由输入帧构建（与 export.make_csv 同口径），范围内快照 diff
    # 自动退休消失的源侧事实及其结构边（跨数据源命名空间互不干扰）。
    repo = repo or MetadataRepository()
    repo.adopt_csv_dir(output)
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
    df_owns = build_owns_edges(df_datasources, df_tables, ds_map)
    try:
        repo.apply(
            repo.diff(
                {
                    "PhysicalTable": df_tables,
                    "Col": df_columns,
                    "Datasource": df_datasources,
                    "HAS_COLUMN": df_has_column,
                    "OWNS": df_owns,
                }
            )
        )
    except IngestViolationError as e:
        print(f"❌ {e}", file=sys.stderr)
        return None
    repo.export_csv(output)

    state_tables = repo.node_frame("PhysicalTable")
    state_columns = repo.node_frame("Col")
    print(
        f"✓ 元数据已导出: {len(repo.node_frame('Datasource'))} 个数据源, "
        f"{len(state_tables)} 张表, {len(state_columns)} 个字段"
    )
    return state_tables, state_columns


def _check_datasource_exists(repo: MetadataRepository, datasource: str) -> bool:
    """校验 ``--datasource`` 是否是本目录已声明的数据源

    ``Datasource`` 帧是「哪个数据源存在」的唯一事实来源（由 `meta meta` 写入，
    业务键列为 ``datasource_name``）。缺帧时无法校验作用域，同样报错返回（不静默
    降级成全局解析：那正好是 `--datasource` 要消除的行为）。

    Args:
        repo: 已收编 output 目录的仓储
        datasource: 待校验的数据源名

    Returns:
        bool: True 表示存在
    """
    df_datasources = repo.node_frame("Datasource")
    if df_datasources is None:
        print(
            f"❌ 无法校验 --datasource '{datasource}'：本目录没有 Datasource.csv，"
            "请先运行 meta meta",
            file=sys.stderr,
        )
        return False

    known = {str(name) for name in df_datasources.get("datasource_name", []) if name}
    if datasource in known:
        return True

    available = "、".join(sorted(known)) if known else "无"
    print(f"❌ 数据源 '{datasource}' 不存在（可用: {available}）", file=sys.stderr)
    return False


def step_rel_export(
    output: Path,
    relationship_file: str,
    repo: MetadataRepository | None = None,
    datasource: str | None = None,
) -> bool:
    """步骤：导出表关系（RELATES_TO 边）。

    0 条有效关系属失败：不调用 ``repo.apply`` / ``repo.export_csv``（不动既有
    RELATES_TO.csv，既不新建也不落只含表头的空表），由 cmd_rel 转为退出码 1。

    Args:
        output: CSV 目录（需已含 PhysicalTable/Col）
        relationship_file: 表关系 JSON 文件
        repo: 仓储（缺省时按 ``GOVIO_HOME`` 新建）
        datasource: 数据源作用域（``meta rel --datasource``）；非 None 时必须存在于
            本目录的 ``Datasource`` 帧，否则报错返回 False（不写 CSV）

    Returns:
        True 表示已导出（≥1 条关系），False 表示失败（未写盘）。
    """
    output.mkdir(parents=True, exist_ok=True)

    repo = repo or MetadataRepository()
    repo.adopt_csv_dir(output)
    df_tables = repo.node_frame("PhysicalTable")
    df_columns = repo.node_frame("Col")
    if df_tables is None or df_columns is None:
        print(
            "❌ 需要先导入元数据（PhysicalTable.csv, Col.csv），请先运行 meta meta",
            file=sys.stderr,
        )
        return False

    if datasource is not None and not _check_datasource_exists(repo, datasource):
        return False

    table_idx_to_id = df_tables["node_id"].tolist()

    try:
        df_relates_to = load_relationships(
            relationship_file, df_tables, df_columns, datasource=datasource
        )
    except RelationshipValidationError as e:
        # 成因中性：既覆盖「0 条有效关系」，也覆盖「任一表引用无法解析导致整份失败」
        print(
            "❌ 关系文件校验失败（存在无法解析的表引用，或没有有效关系），"
            "未导出 RELATES_TO.csv",
            file=sys.stderr,
        )
        for reason in e.reasons[:MAX_REPORTED_REASONS]:
            print(f"   - {reason}", file=sys.stderr)
        if len(e.reasons) > MAX_REPORTED_REASONS:
            print(f"   …共 {len(e.reasons)} 条", file=sys.stderr)
        return False
    except Exception as e:
        print(f"❌ 无法加载关系文件: {e}", file=sys.stderr)
        return False

    # 重命名为图导入所需的列名格式，保留元数据列
    df_relates_to = df_relates_to.rename(
        columns={
            "source": ":START_ID(PhysicalTable)",
            "target": ":END_ID(PhysicalTable)",
        }
    )
    df_relates_to[":START_ID(PhysicalTable)"] = [
        table_idx_to_id[i] for i in df_relates_to[":START_ID(PhysicalTable)"]
    ]
    df_relates_to[":END_ID(PhysicalTable)"] = [
        table_idx_to_id[i] for i in df_relates_to[":END_ID(PhysicalTable)"]
    ]

    try:
        repo.apply(repo.diff({"RELATES_TO": df_relates_to}))
    except IngestViolationError as e:
        print(f"❌ {e}", file=sys.stderr)
        return False
    repo.export_csv(output)
    print(f"✓ RELATES_TO 已导出: {len(df_relates_to)} 个关系 来自[{relationship_file}]")
    return True


def step_std_export(
    output: Path,
    kundb: str,
    workspace_uuid: str,
    repo: MetadataRepository | None = None,
) -> None:
    """步骤：导出数据标准（Standard 节点）。"""
    output.mkdir(parents=True, exist_ok=True)

    std_loader = StandardLoader(kundb, workspace_uuid)
    df_stds = std_loader.Standard.reset_index(drop=True)

    # 空结果守卫：TDS 返回空更像源故障而非「删光」，早退不产生 deleted（PR#29 评审）
    if df_stds.empty:
        print(
            "❌ TDS 未返回任何数据标准（未写入任何 CSV，既有 Standard 状态保持不变）",
            file=sys.stderr,
        )
        return

    assign_node_ids(df_stds, "Standard", "standard_id")

    repo = repo or MetadataRepository()
    repo.adopt_csv_dir(output)
    repo.apply(repo.diff({"Standard": df_stds}))
    repo.export_csv(output)

    print(f"✓ 数据标准已导出: {len(repo.node_frame('Standard'))} 个标准")


def step_compliance_export(
    output: Path,
    kundb: str,
    workspace_uuid: str,
    datasource_file: str,
    repo: MetadataRepository | None = None,
) -> None:
    """步骤：从 TDS 导出已有标准-字段关联（COMPLIES_WITH 边）。"""
    output.mkdir(parents=True, exist_ok=True)

    repo = repo or MetadataRepository()
    repo.adopt_csv_dir(output)
    df_columns = repo.node_frame("Col")
    if df_columns is None:
        print("❌ 需要先导入元数据（Col.csv），请先运行 meta meta")
        return
    df_stds = repo.node_frame("Standard")
    if df_stds is None:
        print("❌ 需要先导入数据标准（Standard.csv），请先运行 meta std")
        return

    try:
        ds_loader = DatasourceLoader(datasource_file)
    except Exception as e:
        print(f"❌ 无法加载数据源声明文件: {e}", file=sys.stderr)
        return

    std_loader = StandardLoader(kundb, workspace_uuid, ds_loader.datasource_map())
    df_compliance = std_loader.StdCompliance  # 已贯标列

    if df_compliance.empty:
        print("✓ TDS 中无已有标准关联数据")
        return

    # column 字段已由 StandardLoader 生成（全限定标识），直接匹配 Col.csv

    # 将 column 字段映射为 node_id
    col_id_map = df_columns.set_index("column")["node_id"].to_dict()
    std_id_map = df_stds.set_index("standard_id")["node_id"].to_dict()

    df_compliance[":START_ID(Col)"] = df_compliance["column"].map(col_id_map)
    df_compliance[":END_ID(Standard)"] = df_compliance["standard_id"].map(std_id_map)

    # 过滤掉映射失败的行
    df_complies = df_compliance.dropna(subset=[":START_ID(Col)", ":END_ID(Standard)"])[
        [":START_ID(Col)", ":END_ID(Standard)"]
    ]

    if df_complies.empty:
        print("⚠ 无匹配的标准-字段关联（可能需要先导入相关元数据和标准）")
        return

    try:
        repo.apply(repo.diff({"COMPLIES_WITH": df_complies}))
    except IngestViolationError as e:
        print(f"❌ {e}", file=sys.stderr)
        return
    repo.export_csv(output)

    print(f"✓ COMPLIES_WITH 已导出: {len(df_complies)} 条关联")


def step_metric_export(
    output: Path,
    metric_file: str,
    repo: MetadataRepository | None = None,
) -> bool:
    """步骤：导出指标维度定义（Metric, Dimension 节点 + 5 种边）。

    Returns:
        True 表示成功，False 表示失败。
    """
    output.mkdir(parents=True, exist_ok=True)

    repo = repo or MetadataRepository()
    repo.adopt_csv_dir(output)
    df_tables = repo.node_frame("PhysicalTable")
    df_columns = repo.node_frame("Col")
    if df_tables is None or df_columns is None:
        print(
            "❌ 需要先导入元数据（PhysicalTable.csv, Col.csv），请先运行 meta meta",
            file=sys.stderr,
        )
        return False

    table_idx_to_id = df_tables["node_id"].tolist()
    col_idx_to_id = df_columns["node_id"].tolist()

    try:
        metric_loader = MetricLoader(metric_file, df_tables, df_columns)
        df_metrics = metric_loader.Metric.reset_index(drop=True)
        df_dimensions = metric_loader.Dimension.reset_index(drop=True)

        assign_node_ids(df_metrics, "Metric", "code")
        assign_node_ids(df_dimensions, "Dimension", "code")

        metric_idx_to_id = df_metrics["node_id"].tolist()
        dim_idx_to_id = df_dimensions["node_id"].tolist()

        # 5 种指标系边（非空才入账，与旧 merge 调用守卫同口径）
        edge_frames: dict[str, pd.DataFrame] = {}

        # USES_TABLE 边
        uses_table = metric_loader.uses_table_edges.copy()
        if not uses_table.empty:
            uses_table[":START_ID(Metric)"] = [
                metric_idx_to_id[i] for i in uses_table[":START_ID(Metric)"]
            ]
            uses_table[":END_ID(PhysicalTable)"] = [
                table_idx_to_id[i] for i in uses_table[":END_ID(PhysicalTable)"]
            ]
            edge_frames["USES_TABLE"] = uses_table

        # REFERS_COLUMN 边
        refers_col = metric_loader.refers_column_edges.copy()
        if not refers_col.empty:
            refers_col[":START_ID(Metric)"] = [
                metric_idx_to_id[i] for i in refers_col[":START_ID(Metric)"]
            ]
            refers_col[":END_ID(Col)"] = [
                col_idx_to_id[i] for i in refers_col[":END_ID(Col)"]
            ]
            edge_frames["REFERS_COLUMN"] = refers_col

        # DERIVED_FROM 边
        derived_from = metric_loader.derived_from_edges.copy()
        if not derived_from.empty:
            derived_from[":START_ID(Metric)"] = [
                metric_idx_to_id[i] for i in derived_from[":START_ID(Metric)"]
            ]
            derived_from[":END_ID(Metric)"] = [
                metric_idx_to_id[i] for i in derived_from[":END_ID(Metric)"]
            ]
            edge_frames["DERIVED_FROM"] = derived_from

        # DIMENSION_USED 边
        dim_used = metric_loader.dimension_used_edges.copy()
        if not dim_used.empty:
            dim_used[":START_ID(Metric)"] = [
                metric_idx_to_id[i] for i in dim_used[":START_ID(Metric)"]
            ]
            dim_used[":END_ID(Dimension)"] = [
                dim_idx_to_id[i] for i in dim_used[":END_ID(Dimension)"]
            ]
            edge_frames["DIMENSION_USED"] = dim_used

        # SUPERSEDES 边
        supersedes = metric_loader.supersedes_edges.copy()
        if not supersedes.empty:
            supersedes[":START_ID(Metric)"] = [
                metric_idx_to_id[i] for i in supersedes[":START_ID(Metric)"]
            ]
            supersedes[":END_ID(Metric)"] = [
                metric_idx_to_id[i] for i in supersedes[":END_ID(Metric)"]
            ]
            edge_frames["SUPERSEDES"] = supersedes

        # A5：Metric/Dimension + 指标边合并单批（Wave 4 单元，同批部分失败不落半态）
        metric_frames: dict[str, pd.DataFrame] = {
            "Metric": df_metrics,
            "Dimension": df_dimensions,
            **edge_frames,
        }
    except Exception as e:
        print(f"❌ 无法加载指标定义文件: {e}", file=sys.stderr)
        return False

    try:
        repo.apply(repo.diff(metric_frames))
    except IngestViolationError as e:
        print(f"❌ {e}", file=sys.stderr)
        return False
    repo.export_csv(output)

    print(
        f"✓ 指标数据已导出: {len(repo.node_frame('Metric'))} 个指标, "
        f"{len(repo.node_frame('Dimension'))} 个维度"
    )
    return True


# ---------------------------------------------------------------------------
# CLI command handlers — 独立子命令（CLI-only，无配置文件依赖）
