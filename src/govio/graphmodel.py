"""图元模型（metamodel）单点声明：CSV 解析与 data-model.md 生成。

6 节点 9 边的类型/属性/属性类型/业务键 + CSV 表头格式 + 必填校验 + 增量分类键
在本模块一处声明（唯一定义点，真源见 docs/specs/data-model.md 的生成规则），由此生成/驱动：

1. CSV 反序列化（`parse_node_csv` / `parse_edge_csv`，收编 falkordb_loader /
   ladybug_loader 的表头容错）与序列化表头（`node_id_header` / `edge_start_header` /
   `edge_end_header`）；
2. 导入校验规则（`metadata.import_report.run_validation_checks` 的
   duplicate/missing/orphan：文件→类型映射、ID 列格式、必填属性 `NodeSpec.required`）；
3. `metadata.node_id` 的 `NODE_PREFIXES` 前缀与 `write_node_csv` 表头；
4. docs/specs/data-model.md 生成：`python -m govio.graphmodel [--check]`，
   生成物入仓，CI 以 `--check` 防漂移（diff 即红，round8 决策 D4）。

声明约定：

- 属性集 = data-model.md「Key Attributes」的声明列（迁移基准）。运行时 CSV 允许
  附加列（如 Col 的 `data_entity_type`），解析/序列化按开放属性列放行，不进声明。
- `NodeSpec.required` 必填口径：ID 列恒检非空；必填属性在 CSV 列存在时检非空
  （缺列不报，容忍历史裁剪 CSV）。
- `diff_key` 为增量分类键（round8 简报 A.3 表，与 A5 共用）：节点用业务键列表达
  （Metric 另含 version/effective_from）；边用 `source`/`target` 占位符表示端点业务键，
  后接边属性键。仅声明，A5 在仓储/ChangeSet 层消费。
"""

import argparse
import difflib
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# 声明形状
# ---------------------------------------------------------------------------

# 属性类型：string=文本；int=整数（CSV 整数文本，入图 INT64）；json=JSON 字符串
ATTR_TYPE_DOC = {"string": "string", "int": "int", "json": "string (JSON)"}

# CSV 表头格式（唯一定义点）
NODE_ID_HEADER = ":ID({node_type})"
EDGE_START_HEADER = ":START_ID({node_type})"
EDGE_END_HEADER = ":END_ID({node_type})"


@dataclass(frozen=True)
class Attr:
    """节点/边属性声明"""

    name: str
    type: str = "string"
    description: str = ""


@dataclass(frozen=True)
class NodeSpec:
    """节点类型声明

    attrs: 声明属性（data-model.md Key Attributes 顺序）
    required: 必填属性名（ID 列恒检，不在此列）
    diff_key: 增量分类键（A.3 表，与 A5 共用）
    dynamic_attrs: 是否有 pivot 动态属性列（Standard）
    id_example: data-model.md「Node ID Format」表示例（文档数据）
    """

    node_type: str
    prefix: str
    business_key: str
    attrs: tuple[Attr, ...] = field(default_factory=tuple)
    required: tuple[str, ...] = field(default_factory=tuple)
    diff_key: tuple[str, ...] = field(default_factory=tuple)
    dynamic_attrs: bool = False
    id_example: str = ""


@dataclass(frozen=True)
class EdgeSpec:
    """边类型声明

    diff_key 中 `source`/`target` 为端点业务键占位符，后接边属性键。
    """

    edge_type: str
    source: str
    target: str
    attrs: tuple[Attr, ...] = field(default_factory=tuple)
    diff_key: tuple[str, ...] = field(default_factory=tuple)


def _attrs(*names: str) -> tuple[Attr, ...]:
    return tuple(Attr(name) for name in names)


# ---------------------------------------------------------------------------
# 元模型声明（6 节点 9 边，顺序即 data-model.md 表格顺序）
# ---------------------------------------------------------------------------

NODE_SPECS: tuple[NodeSpec, ...] = (
    NodeSpec(
        node_type="PhysicalTable",
        prefix="PT",
        business_key="full_table_name",
        attrs=_attrs(
            "full_table_name",
            "schema",
            "table_name",
            "name",
            "data_entity_type",
            "database_name",
        ),
        required=("full_table_name", "name"),
        diff_key=("full_table_name",),
        id_example="PTA1B2C3D4",
    ),
    NodeSpec(
        node_type="Col",
        prefix="CO",
        business_key="column",
        attrs=(
            Attr("column"),
            Attr("column_name"),
            Attr("name"),
            Attr("full_table_name"),
            Attr("data_type"),
            Attr("dtype"),
            Attr("size", "int"),
            Attr("precision", "int"),
            Attr("scale", "int"),
            Attr("order_no", "int"),
        ),
        required=("column", "name"),
        diff_key=("column",),
        id_example="COE5F6G7H8",
    ),
    NodeSpec(
        node_type="Datasource",
        prefix="DS",
        business_key="datasource_name",
        attrs=(
            Attr(
                "datasource_name",
                description="business key，英文唯一名；与 observe 的 `config.datasources` key 一致",
            ),
            Attr("comment", description="中文备注（可选）"),
            Attr("source_type", description="数据源类型，开放取值（见下）"),
            Attr("filter", "json", "治理范围声明，序列化的 filter 对象"),
        ),
        required=("datasource_name",),
        diff_key=("datasource_name",),
        id_example="DS9F6A2B1C3",
    ),
    NodeSpec(
        node_type="Standard",
        prefix="ST",
        business_key="standard_id",
        attrs=_attrs("standard_id", "name"),
        required=("standard_id", "name"),
        diff_key=("standard_id",),
        dynamic_attrs=True,
        id_example="STM3N4O5P6",
    ),
    NodeSpec(
        node_type="Metric",
        prefix="ME",
        business_key="code",
        attrs=_attrs(
            "code",
            "name",
            "business_definition",
            "type",
            "formula",
            "unit",
            "data_type",
            "owner",
            "update_frequency",
            "statistical_scope",
            "time_scope",
            "source_layer",
            "version",
            "effective_from",
        ),
        required=("code", "name"),
        diff_key=("code", "version", "effective_from"),
        id_example="MEQ7R8S9T0",
    ),
    NodeSpec(
        node_type="Dimension",
        prefix="DI",
        business_key="code",
        attrs=_attrs("code", "name", "granularity", "values_example"),
        required=("code", "name"),
        diff_key=("code",),
        id_example="DIU1V2W3X4",
    ),
)

EDGE_SPECS: tuple[EdgeSpec, ...] = (
    EdgeSpec("HAS_COLUMN", "PhysicalTable", "Col", diff_key=("source", "target")),
    EdgeSpec("OWNS", "Datasource", "PhysicalTable", diff_key=("source", "target")),
    EdgeSpec("COMPLIES_WITH", "Col", "Standard", diff_key=("source", "target")),
    EdgeSpec(
        "RELATES_TO",
        "PhysicalTable",
        "PhysicalTable",
        attrs=_attrs(
            "relationship_type", "description", "source_columns", "target_columns"
        ),
        diff_key=("source", "target", "relationship_type"),
    ),
    EdgeSpec("USES_TABLE", "Metric", "PhysicalTable", diff_key=("source", "target")),
    EdgeSpec(
        "REFERS_COLUMN",
        "Metric",
        "Col",
        attrs=_attrs("role"),
        diff_key=("source", "target"),
    ),
    EdgeSpec("DERIVED_FROM", "Metric", "Metric", diff_key=("source", "target")),
    EdgeSpec(
        "DIMENSION_USED",
        "Metric",
        "Dimension",
        attrs=_attrs("usage_type"),
        diff_key=("source", "target"),
    ),
    EdgeSpec(
        "SUPERSEDES",
        "Metric",
        "Metric",
        attrs=_attrs("change_description"),
        diff_key=("source", "target"),
    ),
)


# ---------------------------------------------------------------------------
# 派生查询（调用时查表，保证声明单点生效）
# ---------------------------------------------------------------------------


def _node_spec(node_type: str) -> NodeSpec:
    for spec in NODE_SPECS:
        if spec.node_type == node_type:
            return spec
    raise ValueError(f"未知节点类型: {node_type}")


def _edge_spec(edge_type: str) -> EdgeSpec:
    for spec in EDGE_SPECS:
        if spec.edge_type == edge_type:
            return spec
    raise ValueError(f"未知边类型: {edge_type}")


def node_prefixes() -> dict[str, str]:
    """节点类型 -> ID 前缀（node_id.NODE_PREFIXES 的来源）。"""
    return {spec.node_type: spec.prefix for spec in NODE_SPECS}


def node_csv_files() -> dict[str, str]:
    """节点 CSV 文件名 -> 节点类型（声明顺序）。"""
    return {f"{spec.node_type}.csv": spec.node_type for spec in NODE_SPECS}


def edge_csv_files() -> dict[str, str]:
    """边 CSV 文件名 -> 边类型（声明顺序）。"""
    return {f"{spec.edge_type}.csv": spec.edge_type for spec in EDGE_SPECS}


def integer_attr_names() -> list[str]:
    """整数型属性名（声明顺序去重）：CSV 整数文本、入图 INT64 的口径来源。"""
    names: list[str] = []
    for spec in (*NODE_SPECS, *EDGE_SPECS):
        for attr in spec.attrs:
            if attr.type == "int" and attr.name not in names:
                names.append(attr.name)
    return names


def required_attrs(node_type: str) -> tuple[str, ...]:
    """节点类型的必填属性名（import_report missing_required 的口径来源）。"""
    return _node_spec(node_type).required


def node_id_header(node_type: str) -> str:
    """节点 CSV ID 列表头，如 `:ID(PhysicalTable)`。"""
    return NODE_ID_HEADER.format(node_type=_node_spec(node_type).node_type)


def edge_start_header(edge_type: str) -> str:
    """边 CSV 起点列表头，如 `:START_ID(PhysicalTable)`。"""
    spec = _edge_spec(edge_type)
    return EDGE_START_HEADER.format(node_type=spec.source)


def edge_end_header(edge_type: str) -> str:
    """边 CSV 终点列表头，如 `:END_ID(Col)`。"""
    spec = _edge_spec(edge_type)
    return EDGE_END_HEADER.format(node_type=spec.target)


# ---------------------------------------------------------------------------
# CSV 反序列化（表头容错单点，收编两个 loader 的表头容错）
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ParsedNodeCsv:
    """节点 CSV 解析结果：ID 列按列名识别（位置不强制），其余为属性列。"""

    node_type: str
    id_col: str
    prop_cols: tuple[str, ...]
    df: pd.DataFrame


@dataclass(frozen=True)
class ParsedEdgeCsv:
    """边 CSV 解析结果：端点列按列名识别（位置不强制），全空杂散列已丢弃。"""

    source_type: str
    target_type: str
    start_col: str
    end_col: str
    prop_cols: tuple[str, ...]
    df: pd.DataFrame


def _is_all_empty(series: pd.Series) -> bool:
    """列值全为空（NaN 或空白字符串）判断。"""
    filled = series.fillna("").astype(str).str.strip()
    return bool(filled.eq("").all())


def _read_csv_str(path: Path) -> tuple[pd.DataFrame, list[str]]:
    df = pd.read_csv(path, dtype=str).fillna("")
    cols = [str(c) for c in df.columns]
    df.columns = cols
    return df, cols


def parse_node_csv(path: Path | str) -> ParsedNodeCsv:
    """解析节点 CSV：`:ID(Label)` 列名识别（不在首列时重排兜底）。

    Returns:
        ParsedNodeCsv（df 列序 [id_col, *prop_cols]，列名保持原样）

    Raises:
        ValueError: 表头无可识别 `:ID(...)` 列
    """
    path = Path(path)
    df, cols = _read_csv_str(path)
    id_cols = [c for c in cols if c.startswith(":ID(") and c.endswith(")")]
    if not id_cols:
        raise ValueError(
            f"节点表表头不符合规范: {path.name} 应以 :ID(NodeType) 开头，"
            f"实际列: {cols}；请重新运行 meta 各导出步骤生成规范 CSV"
        )
    id_col = id_cols[0]
    node_type = id_col.removeprefix(":ID(").removesuffix(")")
    prop_cols = tuple(c for c in cols if c != id_col)
    return ParsedNodeCsv(
        node_type=node_type,
        id_col=id_col,
        prop_cols=prop_cols,
        df=df[[id_col, *prop_cols]],
    )


def parse_edge_csv(path: Path | str) -> ParsedEdgeCsv:
    """解析边 CSV：`:START_ID(Src)` / `:END_ID(Dst)` 列名识别（位置不强制）。

    端点列不在最前时重排兜底（历史产物可能带 source,target 等杂散列）；
    全空杂散列直接丢弃并告警；找不到端点列时给出可读错误。

    Returns:
        ParsedEdgeCsv（df 列序 [start_col, end_col, *prop_cols]，列名保持原样）

    Raises:
        ValueError: 表头缺少 `:START_ID(...)` / `:END_ID(...)` 列
    """
    path = Path(path)
    df, cols = _read_csv_str(path)
    start_cols = [c for c in cols if c.startswith(":START_ID(") and c.endswith(")")]
    end_cols = [c for c in cols if c.startswith(":END_ID(") and c.endswith(")")]
    if not start_cols or not end_cols:
        raise ValueError(
            f"边表表头不符合规范: {path.name} 应以 :START_ID(...)、:END_ID(...) 开头，"
            f"实际列: {cols}；请重新运行 meta rel/meta meta 生成规范 CSV，"
            "或手动把端点列移到表头最前"
        )
    start_col, end_col = start_cols[0], end_cols[0]
    prop_cols = [c for c in cols if c not in (start_col, end_col)]
    stray = [c for c in prop_cols if _is_all_empty(df[c])]
    if stray:
        print(
            f"⚠ {path.name}: 杂散/空列 {stray} 已丢弃（边表属性列不允许全空杂散列）",
            file=sys.stderr,
        )
        prop_cols = [c for c in prop_cols if c not in stray]
    source_type = start_col.removeprefix(":START_ID(").removesuffix(")")
    target_type = end_col.removeprefix(":END_ID(").removesuffix(")")
    return ParsedEdgeCsv(
        source_type=source_type,
        target_type=target_type,
        start_col=start_col,
        end_col=end_col,
        prop_cols=tuple(prop_cols),
        df=df[[start_col, end_col, *prop_cols]],
    )


# ---------------------------------------------------------------------------
# data-model.md 生成（生成物入仓，python -m govio.graphmodel [--check]）
# ---------------------------------------------------------------------------

DEFAULT_DATAMODEL_PATH = (
    Path(__file__).resolve().parents[2] / "docs" / "specs" / "data-model.md"
)


def _md_attrs(attrs: tuple[Attr, ...]) -> str:
    return ", ".join(f"`{a.name}`" for a in attrs)


def _render_node_id_rows() -> str:
    return "\n".join(
        f"| {s.node_type} | `{s.prefix}` | `{s.business_key}` | `{s.id_example}` |"
        for s in NODE_SPECS
    )


def _render_node_type_rows() -> str:
    rows = []
    for s in NODE_SPECS:
        if s.dynamic_attrs:
            attrs = f"{_md_attrs(s.attrs)}, plus dynamically pivoted attribute columns"
        else:
            attrs = _md_attrs(s.attrs)
        rows.append(f"| {s.node_type} | {attrs} |")
    return "\n".join(rows)


def _render_datasource_attr_rows() -> str:
    spec = _node_spec("Datasource")
    return "\n".join(
        f"| `{a.name}` | {ATTR_TYPE_DOC[a.type]} | {a.description} |"
        for a in spec.attrs
    )


def _render_edge_rows() -> str:
    rows = []
    for s in EDGE_SPECS:
        extra = _md_attrs(s.attrs) if s.attrs else "--"
        rows.append(f"| {s.edge_type} | {s.source} | {s.target} | {extra} |")
    return "\n".join(rows)


def _render_int_attr_list() -> str:
    return "/".join(f"`{name}`" for name in integer_attr_names())


def render_data_model() -> str:
    """渲染 docs/specs/data-model.md 全文（LF 换行）。

    静态散文段为迁移基准原文；节点/边/ID/属性表格与数值属性列表由
    NODE_SPECS / EDGE_SPECS 生成。
    """
    return (
        "# Data Model -- Node Types, Edge Types, CSV Conventions\n"
        "\n"
        "## Identity Format\n"
        "\n"
        "所有表/列引用使用**带数据源前缀的全限定标识**，跨数据源全局唯一：\n"
        "\n"
        "| 对象 | 格式 | 示例 |\n"
        "|---|---|---|\n"
        "| 表 | `<datasource_name>.<schema>.<table>` | `hr_prod.ihrodb.employee` |\n"
        "| 列 | `<datasource_name>.<schema>.<table>.<column>` | `hr_prod.ihrodb.employee.emp_id` |\n"
        "\n"
        "- `full_table_name` 属性即表全限定标识，`column` 属性即列全限定标识\n"
        "- metric 定义（`source_tables[].full_table_name`）与 relationship 定义（`PhysicalTable`）均使用该格式\n"
        "- 不同数据源中的同名 `schema.table`（如 `hive_prod.dw.orders` 与 `mysql_bi.dw.orders`）是不同的表，生成不同节点\n"
        "\n"
        "> 不提供从旧模型（Application/USE、`schema.table` 标识）到新模型的迁移路径，旧图与旧 CSV 需按新模型重新生成。\n"
        "\n"
        "---\n"
        "\n"
        "## Node ID Format\n"
        "\n"
        "Node IDs are **deterministic 10-character strings**, not sequential integers.\n"
        "\n"
        "### Format\n"
        "\n"
        "```\n"
        "<2-char type prefix><SHA256(business_key)[:8] uppercase hex>\n"
        "```\n"
        "\n"
        "| Node Type | Prefix | Business Key Column | Example |\n"
        "|---|---|---|---|\n" + _render_node_id_rows() + "\n"
        "\n"
        "Generated by `govio.metadata.node_id.make_id()` and `assign_node_ids()`.\n"
        "\n"
        "---\n"
        "\n"
        "## Node Types\n"
        "\n"
        "| Node | Key Attributes |\n"
        "|---|---|\n" + _render_node_type_rows() + "\n"
        "\n"
        "### Datasource\n"
        "\n"
        "逻辑数据来源的信息记录节点。与 `~/.govio/config.yaml` 中 observe 的 `datasources` 按 `datasource_name` 对应，但**不记录任何可达性/连接状态**——连接配置与元数据导入是两条独立时间线，图上只保存治理侧的事实。\n"
        "\n"
        "| Attribute | Type | Description |\n"
        "|---|---|---|\n" + _render_datasource_attr_rows() + "\n"
        "\n"
        "`source_type` 已知取值：`duckdb`、`tds`、`mysql`、`postgres`、`oracle`、`hive`、`trino`；不做 enum 封闭，允许扩展。\n"
        "\n"
        "#### filter\n"
        "\n"
        "```json\n"
        "{\n"
        '  "schemas": ["ihrodb", "IHRO_BILL"],\n'
        '  "include_tables": ["*"],\n'
        '  "exclude_tables": ["tmp_*", "bak_*"]\n'
        "}\n"
        "```\n"
        "\n"
        "| Field | Required | Semantics |\n"
        "|---|---|---|\n"
        "| `schemas` | 是 | 纳入治理范围的 schema 列表 |\n"
        '| `include_tables` | 否 | 表名白名单 glob，缺省 `["*"]` |\n'
        "| `exclude_tables` | 否 | 表名黑名单 glob，优先级高于 include |\n"
        "\n"
        "- 匹配语法：`fnmatch` glob（`*`、`?`、`[seq]`）\n"
        "- 大小写不敏感\n"
        "- **TDS 导入**：`filter` 是实际执行的过滤依据（`filter.schemas` 并集决定抽取范围）\n"
        "- **非 TDS 导入**：实际过滤由 CLI `--schemas` 执行，`filter` 记录本次生效的范围\n"
        "\n"
        "---\n"
        "\n"
        "## Edge Types\n"
        "\n"
        "| Edge | From | To | Extra Attributes |\n"
        "|---|---|---|---|\n" + _render_edge_rows() + "\n"
        "\n"
        "`OWNS` 表示数据源对物理表的治理归属（元数据导入范围内每张表一条），由 `meta meta` 生成，每张 `PhysicalTable` 恰好被一个 `Datasource` 拥有。\n"
        "\n"
        "## Reserved for Future\n"
        "\n"
        "- Node: `Calculation`\n"
        "- Edges: `CALCULATED_BY`, `BASED_ON`\n"
        "\n"
        "---\n"
        "\n"
        "## CSV Conventions\n"
        "\n"
        "FalkorDB/Ladybug bulk-import header format. Node IDs are 10-char strings (not sequential integers).\n"
        "\n"
        "### Node CSVs\n"
        "\n"
        "```\n"
        ":ID(NodeType),attr1,attr2,...\n"
        "PTA1B2C3D4,值1,值2,...\n"
        "```\n"
        "\n"
        "- Column 1: `:ID(NodeType)` -- deterministic string ID (prefix + SHA256 hash)\n"
        "- Remaining columns: node attributes\n"
        "- `node_id` 与 `:ID(NodeType)` 是同一值，节点 CSV **不带**单独的 `node_id` 属性列；\n"
        "  `meta rel` 等步骤读节点 CSV 时在内存中统一为 `node_id`，不回写重复列；\n"
        "  历史产物（`:ID` 与 `node_id` 并存）再次合并时自动治愈为标准格式\n"
        "- `Datasource.csv` 的 `filter` 列存放 JSON 字符串（RFC 4180 引号转义）\n"
        f"- 数值型属性列 {_render_int_attr_list()}（Col/Standard）在 CSV 中为整数文本；\n"
        "  入图时保持数值类型（Ladybug 为 INT64），缺失值兑底 0\n"
        "\n"
        "### Edge CSVs\n"
        "\n"
        "```\n"
        ":START_ID(NodeType),:END_ID(NodeType),attr1,...\n"
        "PTA1B2C3D4,COE5F6G7H8,值1,...\n"
        "```\n"
        "\n"
        "- Column 1: `:START_ID(SourceType)` -- source node string ID\n"
        "- Column 2: `:END_ID(TargetType)` -- target node string ID\n"
        "- Remaining columns: edge attributes\n"
        "- 列序规范：端点列置首，去重列（端点 + 边属性键，如 RELATES_TO 的 `relationship_type`）随后，\n"
        "  元数据列最后；仓储 `export_csv`/`apply` 写盘前按此规范化列序，并剔除全空/未知列\n"
        "  （如历史杂散列 `source,target`，合并旧 CSV 时丢弃不识别的列并告警）\n"
        "\n"
        "### Naming Convention\n"
        "\n"
        "- Node files: `{NodeType}.csv` (e.g., `PhysicalTable.csv`, `Datasource.csv`)\n"
        "- Edge files: `{EDGE_TYPE}.csv` (e.g., `HAS_COLUMN.csv`, `OWNS.csv`)\n"
    )


def main(argv: list[str] | None = None) -> int:
    """data-model.md 生成器入口。

    写模式覆盖生成；`--check` 模式比对入仓生成物，漂移时打印 diff 并返回 1。
    """
    parser = argparse.ArgumentParser(
        prog="python -m govio.graphmodel",
        description="docs/specs/data-model.md 生成器（生成物入仓，--check 防漂移）",
    )
    parser.add_argument(
        "path",
        nargs="?",
        default=str(DEFAULT_DATAMODEL_PATH),
        help="data-model.md 路径（缺省 docs/specs/data-model.md）",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="只比对不写入：生成物漂移时打印 diff 并以退出码 1 结束",
    )
    args = parser.parse_args(argv)
    path = Path(args.path)
    rendered = render_data_model()
    if not args.check:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(rendered, encoding="utf-8", newline="\n")
        print(f"已生成: {path}")
        return 0
    if not path.exists():
        print(f"生成物不存在: {path}", file=sys.stderr)
        return 1
    current = path.read_text(encoding="utf-8")
    if current == rendered:
        print(f"data-model 无漂移: {path}")
        return 0
    diff = difflib.unified_diff(
        current.splitlines(keepends=True),
        rendered.splitlines(keepends=True),
        fromfile=str(path),
        tofile="graphmodel.render_data_model()",
    )
    sys.stderr.writelines(diff)
    print(
        f"data-model 漂移: {path}（请运行 python -m govio.graphmodel 重新生成）",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
