# govio.metadata -- Metadata Loading and Recommendation

Pipeline for extracting metadata from databases, loading app/standard info, defining relationships and metrics, recommending data standards, and generating node IDs.

## URL Scheme 归一与 source 分发（govio.dburl，根级共享）

`src/govio/dburl.py` 是 scheme 归一规则的单点：`normalize_scheme(url)` 取 `://` 前的 scheme、剥 `+driver` 后缀、转小写（`postgresql+psycopg://` → `postgresql`，`trino+https://` → `trino`）；`scheme_to_source(scheme)` 把归一后 scheme 分发到 `--source` 类型：

| 归一 scheme | source | loader |
|---|---|---|
| `duckdb` | `duckdb` | `duckdb_loader` |
| `mysql` | `mysql` | `mysql_loader` |
| `postgres` / `postgresql` | `postgres` | `postgres_loader` |
| `trino` | `trino` | `trino_loader` |

使用方：`meta import-schema`（`cli/meta/commands.py` 按 scheme 分发 source 类型）与 observe 的 SQLAlchemy URL 归一（`observe_data/core/database.py` `_resolve_sqlalchemy_target`），两处共用同一份归一规则，不得各自再写。trino 的 URL 路径仍为 catalog 一段，schema 由 `--schemas` 指定（`cli/meta/common.py` `_build_metadata_loader`）。

归一接受任意 `+driver` 后缀，但 loader 只支持白名单写法（`cli/meta/constants.py` `SOURCE_URL_SCHEMES`，如 mysql 仅 `mysql` / `mysql+pymysql`）：`import-schema` 分发后按白名单预检，不匹配报可读错误（受支持写法清单 + 两步式 `meta meta` 回退）。无 `://` 的裸路径（如 `./data/local.duckdb`）按 DuckDB 文件路径处理。

`meta import-schema` 对脱敏 URL（`onboard` 落盘形态）在进程内用 `govio.crypto.resolve_credential`（凭据「解密回填」单点，见 [config.md](config.md#凭据单点与解析规则goviocrypto)）回填连接密码，返回 SQLAlchemy URL 对象——str/repr 自动打码、percent-encoding 由 SQLAlchemy 处理；`step_meta_export` / `_build_metadata_loader` 的 `db` 参数接受 `str | URL`（import-schema 链传 URL 对象，消除旧「拼回明文 URL 字符串→再 make_url 拆解」的往返；`meta meta --db` 的用户字符串形态与旗标语义逐字节不变），loader 仍按 host/user/password 独立参数传参。明文密码不进 argv / 输出 / 日志 / 异常堆栈，报错中的 URL 一律按 `parse_password_from_url` 同款口径打码（见 docs/specs/cli.md `import-schema` 小节）。

## TDSLoader

`database.py` (formerly `DatabaseLoader`)

Extracts table and column metadata from TDS (metadata database) via SQLAlchemy.

### Constructor

```python
TDSLoader(
    db: str,                          # SQLAlchemy connection URL
    workspace_uuid: str,              # Tenant workspace identifier
    schema_limits: list[str] | None,  # Optional schema name filter
    datasource_map: dict[str, str] | None = None  # schema -> datasource_name 归属映射
)
```

`datasource_map` 将每个 schema 归属到一个 `Datasource`，产出的 `full_table_name` / `column` 为带数据源前缀的全限定标识（见 [data-model.md](data-model.md#identity-format)）。TDS 导入的抽取范围来自 datasource 声明文件中 `filter.schemas` 的并集。

### Properties

| Property | Columns |
|---|---|
| `PhysicalTable` | `full_table_name`, `schema`, `table_name`, `name`, `data_entity_type`, `database_name` |
| `Col` | `column`, `column_name`, `name`, `full_table_name`, `data_entity_type`, `dtype`, `size`, `precision`, `scale`, `order_no`, `data_type` |

### Methods

```python
load_tables() -> pd.DataFrame    # SQL query joining database_table, database, datasource
load_columns() -> pd.DataFrame   # SQL query with data type conversion
```

Oracle type conversion (`_convert_data_type`): NVARCHAR2/VARCHAR2 -> VARCHAR, NUMBER -> DECIMAL/BIGINT/INTEGER, fallback to lowercase.

`database.py` 的 `TABLE_OUTPUT_COLUMNS` / `COLUMN_OUTPUT_COLUMNS` 是 MySQL、PostgreSQL、Trino 共用的列名契约。方言 SQL、注释回退、ordinal 规则与空帧 dtype 仍由各 loader 独立保持；Trino 无列时保留原有空帧 dtype（普通列 `float64`、`data_entity_type` 为 `object`），不因共享列名而改变。

---

## DuckDBLoader

`duckdb_loader.py`

Loads metadata from a local DuckDB file using the duckdb Python library directly (no SQLAlchemy). Produces DataFrames with the same column schema as TDSLoader.

### Constructor

```python
DuckDBLoader(db_path: str, schemas: list[str], datasource_name: str = "")
```

`datasource_name` 用于生成全限定标识，并在导出时生成 `Datasource` / `OWNS` 归属；`schemas` 为非 TDS 导入路径的实际过滤参数（由 CLI `--schemas` 指定）。缺省空串表示不加前缀，仅供 `list_schemas()` 等只读探测场景。

### Properties

| Property | Description |
|---|---|
| `PhysicalTable` | Same schema as TDSLoader, `data_entity_type = "DUCKDB_TABLE"` |
| `Col` | Same schema as TDSLoader, `data_entity_type = "DUCKDB_COLUMN"` |

### Methods

```python
load_tables() -> pd.DataFrame    # Queries duckdb_tables() system table
load_columns() -> pd.DataFrame   # Queries information_schema.columns + duckdb_columns()
list_schemas() -> list[tuple[str, int]]  # Read-only (schema 名, 表数量)，排除内部 schema
close() -> None                  # 释放只读连接（基类 MetadataLoader 默认 no-op）
# 上下文管理器：with DuckDBLoader(...) as loader:
```

并发契约：govio 对数据源**只读**，连接以 `read_only=True` 打开且一次导入复用同一
连接（`_get_conn` 懒建缓存）；被外部写进程占用时抛 `GovioLockFatal`（退出码 6）。
调用方（`step_meta_export` / `_describe_duckdb_schemas`）在 finally 中调用 `close()`。

`list_schemas()` 排除 DuckDB 内部 schema（`information_schema` / `pg_catalog` 以及 `system` / `temp` 目录），仅用于 `--schemas` 写错时由 CLI 给出可用 schema 提示。

构造参数 `schemas` 中出现不存在的 schema 时，`load_tables()` / `load_columns()` 返回空 DataFrame（不报错）；空结果由 `step_meta_export` 的守卫转为失败退出。

---

## MysqlLoader

`mysql_loader.py`

从 MySQL 实例读取 `information_schema.tables` / `information_schema.columns`（仅 BASE TABLE，不含视图），表/列注释取 `TABLE_COMMENT` / `COLUMN_COMMENT`。产出与 DuckDBLoader 相同列结构的 DataFrame，`data_entity_type = "MYSQL_TABLE"` / `"MYSQL_COLUMN"`。

### Constructor

```python
MysqlLoader(
    host: str,
    schemas: list[str],
    port: int = 3306,
    user: str = "root",
    password: str = "",
    database: str = "",
    datasource_name: str = "",
)
```

`schemas` 为非 TDS 导入路径的实际过滤参数（MySQL 中 schema 即库，`TABLE_SCHEMA IN (...)` 参数化过滤）；`datasource_name` 用于生成全限定标识与 `Datasource` / `OWNS` 归属。CLI 接入见 [cli.md](cli.md#data-sources)（`--source mysql`，`--db` 为连接 URL）。

### Methods

```python
load_tables() -> pd.DataFrame    # information_schema.tables（BASE TABLE，含表注释）
load_columns() -> pd.DataFrame   # information_schema.columns（含列注释与类型解析）
```

类型解析（共享实现 `type_parser.parse_type_string(..., strip_numeric_modifiers=True)`，取 `COLUMN_TYPE`）：`decimal(p,s)` → precision/scale，`varchar(n)` / `char(n)` → size，其余 → (0,0,0)。数值类型的 `unsigned` / `zerofill` 后缀在解析前剥离（如 `decimal(10,2) unsigned` → (0,10,2)），`dtype` 保留原始 `COLUMN_TYPE`。注释为空（NULL / ""）时 `name` 回退为表名/列名；`order_no` 取 `ORDINAL_POSITION`。

---

## PostgresLoader

`postgres_loader.py`

表与列来自 `information_schema.tables` / `information_schema.columns`，注释来自 pg_catalog：表注释 `obj_description(oid, 'pg_class')`、列注释 `col_description(oid, attnum)`。产出与 DuckDBLoader 相同列结构的 DataFrame，`data_entity_type = "POSTGRES_TABLE"` / `"POSTGRES_COLUMN"`。

### Constructor

```python
PostgresLoader(
    host: str,
    schemas: list[str],
    dbname: str = "postgres",
    port: int = 5432,
    user: str = "postgres",
    password: str = "",
    datasource_name: str = "",
)
```

`schemas` 过滤为 `table_schema = ANY(%s)` 参数化；`datasource_name` 语义与 MysqlLoader 一致。CLI 接入见 [cli.md](cli.md#data-sources)（`--source postgres`，`--db` 为连接 URL）。

### Methods

```python
load_tables() -> pd.DataFrame    # information_schema.tables + obj_description 表注释
load_columns() -> pd.DataFrame   # information_schema.columns + col_description 列注释
```

类型解析（共享实现 `type_parser.parse_type_attributes`，取 `character_maximum_length` / `numeric_precision` / `numeric_scale` 属性列而非类型串）：`character varying` / `character` / `bit(n)` → size，`numeric` / `decimal` → precision/scale，其余 → (0,0,0)（整型 `numeric_precision` 是位宽语义，不计入 precision）。`order_no` 按 `ordinal_position` 排序后每表从 1 连续递增（删列导致 attnum 空洞时重排，保证 `recommender.py` 依赖的 `order_no == 1` 首列语义）。

---

## TrinoLoader

`trino_loader.py`

Loads metadata from a Trino database connector. 使用 Trino 原生 `SHOW TABLES` / `SHOW COLUMNS` 语句（不依赖 `information_schema` 的 comment 列），产出与 DuckDBLoader 相同列结构的 DataFrame，`data_entity_type = "TRINO_TABLE"` / `"TRINO_COLUMN"`。

### Constructor

```python
TrinoLoader(
    host: str,
    catalog: str,
    schemas: list[str],
    port: int = 8080,
    user: str = "trino",
    http_scheme: str = "http",
    auth: object | None = None,
    datasource_name: str = "",
)
```

`auth` 传 trino 认证对象（如 `trino.auth.BasicAuthentication`）；CLI 接入见 [cli.md](cli.md#data-sources)（`--source trino`，`--db` 为连接 URL，路径一段即 catalog）。

### Methods

```python
load_tables() -> pd.DataFrame    # 逐 schema SHOW TABLES FROM catalog.schema
load_columns() -> pd.DataFrame   # 逐表 SHOW COLUMNS FROM catalog.schema.table
```

SHOW TABLES 不返回表注释，`name` 回退为 table_name；SHOW COLUMNS 的注释列非空时作为列展示名。

类型解析（共享实现 `type_parser.parse_type_string`，取 `Type` 列的类型串，不剥离修饰后缀）：`decimal(p,s)` → precision/scale，`varchar(n)` / `char(n)` → size，其余 → (0,0,0)。

---

## type_parser.py

列类型 → `(size, precision, scale)` 的共享解析实现，供 MysqlLoader / PostgresLoader / TrinoLoader 复用（原先三份方言实现收敛于此）。

```python
parse_type_string(type_str: str, *, strip_numeric_modifiers: bool = False) -> tuple[int, int, int]
# 串式语法：MySQL COLUMN_TYPE（strip_numeric_modifiers=True，剥离 unsigned/zerofill）
#           Trino SHOW COLUMNS Type 列（默认不剥离）
# decimal(p,s) -> (0,p,s)；decimal(p) -> (0,p,0)；varchar(n)/char(n) -> (n,0,0)；其余/不匹配 -> (0,0,0)

parse_type_attributes(
    data_type: str,
    character_maximum_length: float | None,
    numeric_precision: float | None,
    numeric_scale: float | None,
) -> tuple[int, int, int]
# 属性式语法：PostgreSQL information_schema 的类型属性列
# character varying/character/bit/bit varying -> (character_maximum_length,0,0)
# numeric/decimal -> (0,numeric_precision,numeric_scale)；其余 -> (0,0,0)
```

- 共享常量：`STRING_ARG_TYPES` / `DECIMAL_ARG_TYPES`（串式语法的字符/小数类型名）、`LENGTH_ATTRIBUTE_TYPES` / `DECIMAL_ATTRIBUTE_TYPES`（属性式语法），两套语法各自维护类型名集合，避免串式语法误吞 `bit(8)` 之类方言差异
- 整型一律 `(0,0,0)`：MySQL `int(11)` 的括号参数是显示宽度、PostgreSQL 整型 `numeric_precision` 是位宽，均与 decimal 精度语义不同
- 属性值判空统一走 `pd.notna`（SQL NULL 经 `pd.DataFrame` 承接为 NaN，`int(NaN)` 会抛 `ValueError`）
- 等价性基线：`tests/test_type_parser.py` 的用例矩阵取自重构前三份实现的逐例输出快照

---

## DatasourceLoader

`datasource.py`

加载并校验 datasource 声明文件（`datasource.json`，schema 见 [Datasource Schema](#datasource-schema-datasource_schemajson)），生成 `Datasource` 节点数据与 schema 归属映射。

### Constructor

```python
DatasourceLoader(datasource_file: str | Path)  # 加载并完成 JSON Schema + 语义校验
```

### Methods

```python
get(datasource_name: str) -> DatasourceDef        # 按名取声明（缺失抛 KeyError）
schemas_for(datasource_name: str) -> list[str]    # 该数据源 filter.schemas
datasource_for_schema(schema: str) -> str | None  # schema -> datasource_name 反查
all_schemas() -> list[str]                        # filter.schemas 并集（TDS 抽取范围）
datasource_map() -> dict[str, str]                # schema -> datasource_name 映射
matches_table(schema: str, table_name: str) -> bool  # filter 执行（按归属数据源）
```

### Properties

| Property | Type | Columns |
|---|---|---|
| `Datasource` | Node DataFrame | `datasource_name`, `comment`, `source_type`, `filter` |
| `defs` | `list[DatasourceDef]` | 全部数据源声明 |

`DatasourceDef`（`datasource_name` / `source_type` / `name` / `filter`）提供 `schemas`、`filter_json`、`matches_table()`、`to_row()`；模块级工具函数：`qualify()`（加数据源前缀）、`resolve_datasource()`（schema 反查，未归属抛 ValueError）、`make_datasource_def()`（非 TDS 自动声明）、`filter_frames()`（按 filter 过滤表/列）、`build_owns_edges()`（OWNS 边）。

语义约束：

- `datasource_name` 全局唯一（英文，与 observe 的 `config.datasources` key 一致），重复即报错
- `comment` 为中文备注，可选
- 同一 schema 不得出现在多个条目的 `filter.schemas` 中（归属唯一）
- 非 TDS 导入且未提供声明文件时，由 CLI 参数构造等价定义：`source_type` 取导入源类型，`filter.schemas` 取 `--schemas`

---

## StandardLoader

`standard.py`

Loads data standards and compliance info from governance DB.

### Constructor

```python
StandardLoader(db: str, workspace_uuid: str, datasource_map: dict[str, str] | None = None)
```

提供 `datasource_map` 时，`StdCompliance` 的 `full_table_name` / `column` 为全限定标识（与 Col.csv 一致，供 COMPLIES_WITH 匹配）；缺省保持 `schema.table[.column]` 原始标识。

### Properties

| Property | Columns |
|---|---|
| `Standard` | `standard_id`, `name`, plus dynamically pivoted attribute columns |
| `StdCompliance` | `standard_id`, `standard_name`, `database_name`, `full_table_name`, `column`, `column_name`, `name`, `data_entity_type`, `dtype`, `size`, `precision`, `scale` |

### Methods

```python
load_standard_connects() -> pd.DataFrame  # Joins standard_conn, standard_basic, navigation
load_standards() -> pd.DataFrame          # CTE + pivot key-value attributes into columns
```

---

## RelationshipLoader

`relationship.py`

Validates and loads table relationships from JSON.

### Constants

```python
VALID_RELATIONSHIP_TYPES = {"one_to_one", "one_to_many", "many_to_one", "many_to_many"}
```

### Constructor

```python
RelationshipLoader(json_path: str, df_tables: pd.DataFrame, df_columns: pd.DataFrame, *, datasource: str | None = None)
```

`datasource` 为数据源作用域（`meta rel --datasource`）；`None` 时按 Q1 的全局唯一后缀补全（行为逐字节不变）。

### Methods

```python
load_json() -> dict                                              # Parse JSON；先表引用归一（唯一后缀补全）再 jsonschema 校验
validate() -> None                                               # 同上（只校验不取边）
validate_relationship(rel: dict, index: int) -> bool             # 结构校验（缺字段/非法 relationship_type 记拒绝原因）
validate_table_and_columns(rel: dict, index: int) -> bool        # 解析表引用（精确 → 作用域/唯一后缀补全）并用解析后的全限定名校验列
load_relationships() -> pd.DataFrame                             # Full pipeline -> edge rows；0 条有效关系抛异常
_validate_table_exists(table_name, context) -> str | None         # 表引用解析：全限定名，None = 未命中/多候选/跨源矛盾
```

Result columns: `source`, `target`, `relationship_type`, `description`, `source_columns`, `target_columns`

### 表引用解析与补全（schema 严格 + CLI 宽容）

`PhysicalTable` 的契约是全限定名 `<datasource>.<schema>.<table>`（`relationship_schema.json` 的 `pattern`
`^[^.]+\.[^.]+\.[^.]+$` 强制）。实际入口 `meta rel` 先做**内存内归一**再走 schema 校验，两者分工如下：

| 环节 | 行为 |
|---|---|
| 全限定名精确命中 `full_table_name` | 原样使用（带 `datasource` 时还要求第一段一致，否则报跨源矛盾，见下） |
| 缺前缀：`schema.table` / 裸 `table`，后缀匹配唯一 | 补全为全限定名；逐条映射走 `logger.info`（裸表名升 `warning`），累计到 `loader._autocompletions` |
| 缺前缀但多候选 | 不猜：报出候选 `full_table_name`（单 context 最多 10 个 + `…`），抛 `RelationshipValidationError` |
| 0 候选（含 4 段以上错位输入） | 不猜：报错含「表引用必须是 `<datasource>.<schema>.<table>`」指引 + 候选查看途径 |
| 补全成功但用户文件 | 不写入（仅在内存中改） |

成功且发生过补全时，loader 额外给一条汇总告警「该文件表引用未使用全限定名 …, 已在内存中补全 N 处（如 a.b.c → x.a.b.c、…），建议直接改写文件」——**N 后附最多 3 条映射示例**
（`MAX_LISTED_MAPPINGS`，超出以 `、…` 收尾）。逐条映射走 `logger.info`，且 `meta` 命令未配置 logging、
终端默认不输出，因此示例是该告警存在的意义：用户不读日志也知道补了什么。

### 数据源作用域解析（`datasource` 非 None）

给 `datasource`（`meta rel --datasource X`）时，解析变成**确定性**的，且不再做全局后缀匹配
（两段式在同一目录内有多个同名 `schema.table` 时不再多候选报错）：

| 顺序 | 条件 | 结果 |
|---|---|---|
| a | 引用精确命中 `full_table_name` | 第一段（数据源）`== X` → 直接用；否则报「表 '<full>' 属于数据源 'A'，与 --datasource 'X' 不一致」 |
| b | `<X>.<引用>` 精确命中 | 用该行（`schema.table` / 裸 `table` 都靠这一步；映射走 `logger.info`：「已按 --datasource X 解析为 …」） |
| c | 仍不命中 | 只在数据源 `X` 作用域内（第一段 `== X`）做后缀唯一匹配：唯一则用；0 或多候选报错 |

作用域内失败的原因文案与全局口径区分开：`在数据源 'X' 内不存在（无候选）` /
`在数据源 'X' 内有 N 个候选（…）`。作用域补全同样累计到 `loader._autocompletions`，
因此成功的汇总告警文案与全局路径一致（沿用 Q1 文案）。加载器自己不校验 `X` 是否存在
（它只拿到 `PhysicalTable` 帧）——`step_rel_export` 从仓储的 `Datasource` 帧（`datasource_name`
列）校验，不存在则报错不写 CSV。

`RelationshipValidationError(Exception)`（`reasons: list[str]`，每条一行可读原因）在两类情形抛出：

- 有表引用无法解析（0 命中 / 多候选 / 与 `datasource` 作用域矛盾）——即便其它关系有效也整体失败，不静默丢边
- `relationships` 非空但 0 条有效关系（表引用/列全部不匹配），此时 `reasons` 含首个未匹配表名与候选

`validate_table_and_columns` 用**补全后的全限定名**做列校验与 `ID` 解析；拒绝原因（表/列/结构）
统一累计到 `loader._rejections`（同一原因只记一次），供 CLI 打印摘要。`source` / `target`
的列归一化与 ID 解析由内部 `_validate_endpoint_columns` 共用，仍按 source 后 target 的顺序执行；
失败不回滚先前端点的内存修改，失败端点不写 ID，既有告警与拒绝原因不变。

### Convenience Function

```python
load_relationships(json_path, df_tables, df_columns, *, datasource=None) -> pd.DataFrame
```

Raises `RelationshipValidationError`（透传 loader 的判定，见下节）。

### JSON Format

```json
{
  "version": "1.0",
  "relationships": [
    {
      "source": {"PhysicalTable": "hr_prod.ihrodb.employee", "Cols": ["dept_id"]},
      "target": {"PhysicalTable": "hr_prod.ihrodb.department", "Cols": ["dept_id"]},
      "relationship_type": "many_to_one",
      "description": "..."
    }
  ]
}
```

`PhysicalTable` / `Cols` 使用全限定标识（见 [data-model.md](data-model.md#identity-format)），结构约束由 `relationship_schema.json` 定义（见 [Relationship Schema](#relationship-schema-relationship_schemajson)）。`Cols` 用的是表内简单列名，与补全后的全限定表名拼成 `column` 再对 `Col.csv` 校验。

---

## Node ID Generator

`node_id.py`

Generates deterministic 10-character string IDs for graph nodes.

### ID Format

```
<2-char type prefix><SHA256(business_key)[:8] uppercase hex>
```

| Node Type | Prefix | Business Key Column |
|---|---|---|
| PhysicalTable | `PT` | `full_table_name` |
| Col | `CO` | `column` |
| Datasource | `DS` | `datasource_name` |
| Standard | `ST` | `standard_id` |
| Metric | `ME` | `code` |
| Dimension | `DI` | `code` |

前缀与 CSV 表头格式（`:ID(NodeType)`）由 `govio.graphmodel` 元模型单点声明派生
（`NODE_PREFIXES = graphmodel.node_prefixes()`，`write_node_csv` 表头取
`graphmodel.node_id_header()`）；`make_id` / `assign_node_ids` 生成逻辑不变。

### Functions

```python
make_id(node_type: str, business_key: str) -> str
# Returns 10-char string ID, e.g., "PTA1B2C3D4"

assign_node_ids(df: pd.DataFrame, node_type: str, key_col: str) -> None
# In-place adds "node_id" column to df. Raises ValueError on missing keys or ID collisions.

write_node_csv(df: pd.DataFrame, path: Path, node_type: str) -> None
# Writes CSV with :ID(NodeType) as first column header.
```

---

## StandardRecommender

`recommender.py`

k-NN collaborative filtering for recommending data standards to non-compliant columns. Uses TF-IDF character n-gram vectorization with cosine similarity.

### Constants

```python
DEFAULT_WEIGHTS = {'table': 0.20, 'name': 0.26, 'comment': 0.22, 'type': 0.22, 'numeric': 0.10}
DEFAULT_K_NEIGHBORS = 5
DEFAULT_TOP_N = 3
MIN_SIMILARITY = 0.7
NGRAM_N = 2
```

### Constructor

```python
StandardRecommender(
    std_compliance: pd.DataFrame,
    weights: dict[str, float] | None = None,
    k_neighbors: int = DEFAULT_K_NEIGHBORS,
    top_n: int = DEFAULT_TOP_N,
    min_similarity: float = MIN_SIMILARITY
)
```

Features: table name, column name, column comment, data type (encoded), numeric features (size, precision, scale). Weights normalized to sum 1.0. Pre-computes feature matrix on init.

### Methods

```python
find_k_neighbors(column: pd.Series, exclude_columns: set[str] | None) -> list[tuple[int, float]]
recommend(column: pd.Series) -> list[dict[str, Any]]
batch_recommend(columns: pd.DataFrame, exclude_compliant: bool = True) -> pd.DataFrame
evaluate(test_columns: pd.DataFrame, test_standards: dict[str, str]) -> dict[str, float]
```

### Factory Function

```python
create_recommender(std_compliance, weights=None, k_neighbors=5, top_n=3) -> StandardRecommender
```

---

## MetricLoader

`metric.py`

Loads and validates metric definitions from JSON against `metric_schema.json`.

### Constructor

```python
MetricLoader(metric_file: str, df_tables: pd.DataFrame, df_columns: pd.DataFrame)
```

Validates:
- JSON Schema (draft-07，`jsonschema.FormatChecker()` 已传——`format` 在 draft-07 下默认仅作注解，不传即不校验)
- Source tables exist in metadata
- Derived_from references exist
- Dimension codes exist in shared_dimensions
- No cycles in derived_from DAG

### Properties

| Property | Type | Columns |
|---|---|---|
| `Metric` | Node DataFrame | `code`, `name`, `business_definition`, `type`, `formula`, `unit`, `data_type`, `owner`, `update_frequency`, `statistical_scope`, `time_scope`, `source_layer`, `version`, `effective_from` |
| `Dimension` | Node DataFrame | `code`, `name`, `granularity`, `values_example` |
| `uses_table_edges` | Edge DataFrame | `:START_ID(Metric)`, `:END_ID(PhysicalTable)` |
| `refers_column_edges` | Edge DataFrame | `:START_ID(Metric)`, `:END_ID(Col)`, `role` |
| `derived_from_edges` | Edge DataFrame | `:START_ID(Metric)`, `:END_ID(Metric)` |
| `dimension_used_edges` | Edge DataFrame | `:START_ID(Metric)`, `:END_ID(Dimension)`, `usage_type` |
| `supersedes_edges` | Edge DataFrame | `:START_ID(Metric)`, `:END_ID(Metric)`, `change_description` |

内部 `_remap_metric_edges` 将五类边的临时行索引端点转换为确定性节点 ID：返回新 DataFrame、不修改输入，按 `USES_TABLE`、`REFERS_COLUMN`、`DERIVED_FROM`、`DIMENSION_USED`、`SUPERSEDES` 的固定顺序返回非空边。`cli/meta/steps.py::step_metric_export` 与 `export.make_csv` 共用该实现，异常仍由各自既有边界处理。

### Convenience Function

```python
load_metrics(metric_file, df_tables, df_columns) -> MetricLoader
```

---

## Metric Schema (`metric_schema.json`)

JSON Schema (draft-07) for metric definitions:

- **Root**: `version` (must be `"1.0"`), `metrics` (array, minItems 1), optional `shared_dimensions`
- **metric**: requires `code`, `name`, `business_definition`, `type` (`"atomic"` | `"derived"`), `unit`, `data_type`, `source_layer` (`"DWD"` | `"DWS"` | `"DM"`)
  - `type == "atomic"` -> requires `source_tables`，且 `source_tables` `minItems: 1`（空数组不被接受）
  - `type == "derived"` -> requires `derived_from` + `formula`，且**禁止** `source_tables`（`not: {required: ["source_tables"]}`，对齐 [semantic-layer.md](../semantic-layer.md) 约束规则）
  - `effective_from`: `type: ["string", "null"]` + `format: "date"`——`MetricLoader` 传 `jsonschema.FormatChecker()`，非法日期实测被拒；**空串 `""` 同样非法**（FormatChecker 对 `format: date` 失败），未取值请写 `null`（导出的 CSV 空单元格抄成手写 JSON 空串是现实路径）
- **source_table**: requires `full_table_name`（`pattern: "^[^.]+\\.[^.]+\\.[^.]+$"` 强制全限定标识 `<datasource_name>.<schema>.<table>`）, optional `columns` array
- **source_column**: requires `column_name`, `role` (`"measure"` | `"filter"` | `"dimension_ref"`)
- **dimension**: requires `code`, `name`
- **dimension_ref**: requires `code`, `usage_type` (`"filter"` | `"group"` | `"slice"`)

文件路径：`src/govio/metadata/metric_schema.json`；可通过 `govio-cli meta schema metric` 输出，供外部 agent 生成标准指标定义。

**指标侧不做后缀补全**：与 [RelationshipLoader](#relationshiploader) 的宽容通道不同，`MetricLoader` 没有任何
表名归一逻辑——两段式 / 裸表名 `full_table_name` 会直接 `pattern` 失败，并透出 jsonschema 原文
（`'schema.t_bill' does not match '^[^.]+\\.[^.]+\\.[^.]+$'` 一类英文消息，不改写成中文指引；
本轮 nonGoals 明确不改指标侧校验/补全）。报错路径指向 `metrics[i].source_tables[j].full_table_name`，
照提示改成 `<datasource_name>.<schema>.<table>` 即可。

---

## caliber.py

口径冲突检测（`govio.cli.sql._caliber` 的比对内核，可单测）：

```python
extract_sql_facts(sql) -> SqlFacts            # 聚合调用/引用列/WHERE 维度三元组/时间窗与粒度
compare_metric(metric, facts) -> dict         # {metric, status, differences}
check_caliber(metrics, sql) -> dict           # {results: [...]}
read_metric_caliber(graph, ref) -> CaliberMetric | None  # code 或节点 ID
```

- SQL 事实提取基于 [sqlparse](https://pypi.org/project/sqlparse/) 分词（不依赖方言语义
  分析）：聚合调用走 `Function` 节点递归（支持 `SUM(COALESCE(x,0))` 嵌套参数）、
  WHERE 走 `Where` 节点（子查询内的 `GROUP BY` 不再截断外层 WHERE）、星号展开 vs
  乘号由 `Token.Wildcard` vs `Token.Operator` 区分。

- 比对维度：

  | aspect | SQL 侧事实 | 指标侧声明 | 证据强度 |
  |---|---|---|---|
  | `aggregation` | 聚合调用（函数/DISTINCT/参数表达式，按 `_canonical_expr` 归一） | `formula`/定义里的显式 `FUNC(col)`；中文语义提示为弱证据 | 显式=确定，提示=存疑 |
  | `filter` | 剔除词子串（旧路径）+ **维度限定三元组**（列/算子/值集合） | 剔除短语；`Dimension.values_example` 枚举码值 ∩ 定义文本、`usage_type`、`REFERS_COLUMN role` | 三元组结构化=可比对；子串路径只存疑 |
  | `time_scope` | 时间窗字面量（`INTERVAL` 等）+ 显式粒度（`DATE_TRUNC`/`YEAR()`…） | 定义里的「近30天」类窗口 + 「按月/季度/日粒度」类声明 | 双侧明确才比对 |
  | `column` | SQL 引用列 | `REFERS_COLUMN(role=measure)` + 聚合参数列（measure-first） | 确定 |

- 维度限定三元组（X19）：从**所有** WHERE 节点（含子查询/CTE）按顶层 AND/OR 切谓词，
  `BETWEEN ... AND ...` 不误切、括号内复合条件展开、`NOT (...)` 丢弃；算子归一为
  `= != > >= < <= IN NOT IN LIKE NOT LIKE IS NULL IS NOT NULL BETWEEN`；值集合**只**接受
  引号串/数字字面量（子查询、参数占位、列间等值一律视为不可枚举，不猜测）；
  列名与表达式共用 `_canonical_expr` 归一口径。
- 维度声明对齐（X19）：`read_metric_caliber` 另读 `DIMENSION_USED` → `Dimension`
  （`code`/`name`/`values_example` + 边属性 `usage_type`）。声明限定取值 = 枚举码值出现在
  `business_definition + statistical_scope + time_scope` 文本内且不在剔除短语区间；
  `usage_type=filter|slice` 为显式限定维度，`group` 需文本另有正向限定线索词。
  维度读不到（图库缺 `Dimension` 标签等）时**降级为无维度声明**并告警，不使命令失败。
- 判定纪律：**宁可 unknown 不误报 conflict**。conflict 仅在证据确定时给出（聚合签名或参数
  表达式不匹配 / 明确时间窗不相交 / 明确时间粒度不相交 / 计量列缺失且无 `*` 展开 /
  维度限定实质矛盾：限定到同维度其它声明枚举值、声明限定在整条 SQL 无落点、
  结果只取声明剔除的取值）；中文语义提示、剔除类词子串、取值不可枚举、按维度分组而非限定、
  SQL 附加未声明限定、`COUNT(*)` 等弱证据一律降级 unknown。
- 降噪：无维度声明的指标不产 `filter` 条目；`dimension_ref` 列缺失不产 `column` 条目
  （measure-first）；时间窗/粒度在 SQL 侧无显式形态时不产条目。判定矩阵与三态边界详见
  `docs/tasks/X19-caliber-dimension-substance/design.md`。
- 输出契约（map 侧消费）：三态取值 `consistent`/`conflict`/`unknown` 与 `differences` 条目
  键 `aspect/expected/found/detail` 不变，`aspect` 集合未新增。

- `read_metric_caliber` 接收调用方注入的图对象（GraphFactory 产物）：FalkorDBGraph/LadybugGraph
  走 `.query`（Cypher）；本模块不建连。

---
## Relationship Schema (`relationship_schema.json`)

JSON Schema (draft-07) for table relationship definitions（文件路径 `src/govio/metadata/relationship_schema.json`）：

- **Root**: `version` (must be `"1.0"`), `relationships` (array, minItems 1)，`additionalProperties: false`
- **relationship**: requires `source`, `target`, `relationship_type`
  - `relationship_type`: `"one_to_one"` | `"one_to_many"` | `"many_to_one"` | `"many_to_many"`
  - `source` / `target`: requires `PhysicalTable`（`pattern: "^[^.]+\\.[^.]+\\.[^.]+$"` 强制全限定标识 `<datasource_name>.<schema>.<table>`）、`Cols`（string array, minItems 1，支持复合键）
  - optional `description`: string
- 可通过 `govio-cli meta schema relationship` 输出

**两侧分工**：schema 按全限定名严格（两段式文档直接校验会被 `pattern` 拒绝），而 `meta rel` 在 schema 校验前
先做唯一后缀补全（见上文 [RelationshipLoader](#relationshiploader) 的表引用解析小节）。
两者不矛盾：schema 是对外契约（`meta schema relationship` 输出 / 外部校验器）、loader 侧宽容仅为手工文件的
兼容通道，且补全成功会告警指引改写文件；无法补全时仍失败（见 [cli.md](cli.md) 的 `rel` Subcommand 节）。

**已知限制**：`pattern` 的三段式口径使「表名或 schema 名自带点」的表（`full_table_name` 达 4 段以上）
既无法被精确引用，也可能在裸 `table` / `schema.table` 后缀匹配里**命中 4 段名而被补全成 4 段**，随后死于
同一 `pattern` 的英文报错。当前入仓数据无此形态；若将来出现，需要放宽 pattern（或改为在 loader 侧放弃
pattern 而以 `PhysicalTable.full_table_name` 为准）——本轮不处理。

---

## Datasource Schema (`datasource_schema.json`)

JSON Schema (draft-07) for datasource declaration files（文件路径 `src/govio/metadata/datasource_schema.json`）：

- **Root**: `version` (must be `"1.0"`), `datasources` (array, minItems 1)，`additionalProperties: false`
- **datasource**: requires `datasource_name`, `source_type`
  - optional `comment`: 中文备注
  - `datasource_name`: 英文唯一名，与 observe 的 `config.datasources` key 一致
  - `source_type`: 开放字符串，已知取值 `duckdb` / `tds` / `mysql` / `postgres` / `oracle` / `hive` / `trino`
  - optional `filter`: requires `schemas` (array, minItems 1)；optional `include_tables` / `exclude_tables`（glob 数组）
- **语义校验**（超出 JSON Schema，由 `DatasourceLoader` 执行）：`datasource_name` 唯一、schema 归属唯一
- 可通过 `govio-cli meta schema datasource` 输出

---

## repository.py

元数据仓储（round8 A4）：以嵌入式 SQLite（`~/.govio/meta.sqlite3`，路径可注入）为载体，CSV 降为导出格式。

```python
MetadataRepository(path=None)      # 按数据源全限定标识隔离；支持上下文管理器
diff(frames) -> ChangeSet           # 与仓储现状按业务键分类（分类键消费 graphmodel A.3 声明）
apply(changeset, record_changes=True) -> None
snapshot() -> dict                 # 当前状态快照
node_frame(node_type) -> DataFrame | None
export_csv(output) -> list[Path]   # 导出 CSV（列序按元模型规范化，供 loader 消费）
peek_changes(entities=None) -> dict  # 只读分类计数（不清零，供易失败动作前置读取）
take_changes(entities=None) -> dict  # 取用并清零分类计数（changes 结构：nodes/edges 按类型 + totals）
                                    # entities 非空时只订阅这些实体（`meta graph --only`），其余增量为下一次报告保留
adopt_csv_dir(csv_dir) -> None     # 存量 CSV 目录收编入仓储
```

- ChangeSet 一等公民：`EntityChanges`（added/updated/skipped/deleted 四分类）+ `report_changes()`；分类口径与下文 `changes` 口径一致
- `apply` 内核强制摄取波次（Wave 1 原子批次 Datasource/PT/Col/OWNS/HAS_COLUMN → Standard → COMPLIES_WITH 依赖 Col → RELATES_TO/指标依赖 PT/Col）与边引用完整性：违规抛 `WaveViolationError`/`ReferenceIntegrityError` 可读错误；Wave 1 同批部分失败不落半态
- `diff` 的 deleted 语义二分：源侧事实（表/列/标准）随范围内快照 diff 产生 deleted；治理决策（贯标/关系/指标）永不自动删；deleted 仅进口径报告（changes 四键），图中幽灵留 `--mode rebuild` 清理
- 原 `merge.py` 与 `import-delta.json` 机制已随仓储化退役

---

## import_report.py

导入校验报告与增量统计（`meta graph` / `meta import-schema` 的报告产出，与图后端无关）。

```python
# 增量分类已迁 metadata/repository.py（MetadataRepository / ChangeSet / classify_rows），
# 原 merge.py + import-delta.json 机制退役；changes 由仓储 take_changes() 提供

collect_import_counts(frames) -> dict[str, dict[str, int]]
# 各节点/边类型导入行数（只统计表头符合约定的固定文件名 CSV）

read_applied_frames(csv_dir) -> dict[str, ParsedNodeCsv | ParsedEdgeCsv]
# 本轮实际交给图 loader 的目录帧：用 graphmodel 的 node_csv_files()/edge_csv_files()
# 逐文件按 loader 同口径解析；表头不合约定/不可读的文件跳过

collect_applied_counts(frames, only=None) -> dict[str, Any]
# 本次交给 loader 的行数（nodes/edges 按实体名 + totals）；only 非空时只统计所选中实体

run_validation_checks(frames) -> list[dict]
# 三项校验：duplicate_node_ids / missing_required / orphan_edges
# 每项 {name, status: "pass"/"fail", count, examples}（样例最多 5 条）

build_import_report(frames, csv_dir, mode, backend, changes=None, *,
                    applied=None, graph_state=None, only=None) -> dict
write_import_report(report, path) -> Path  # 整体序列化后单次写入，失败不留半截
```

- `frames`（`MetadataRepository.snapshot()` 或 `read_csv_dir`）驱动 `import_counts`/`checks`；
  `applied` 的取数源不同：缺省由 `read_applied_frames(csv_dir)` 现读现算，即**本轮真正交给
  loader 的 `--output` 目录**，**不用 `snapshot()`**——仓储全局持久且 `adopt_csv_dir` 不清理，
  共享仓储/多目录时快照会虚报（例：dirA 全量后再用只放几条边的 dirB 跑 `meta graph`，
  快照仍报 dirA 的全部实体，而 loader 只读了 dirB）
- `graph_state` 由 `govio.graph.graph_state` 生成（`ladybug_graph_state` / `falkordb_graph_state`
  写图后实测计数；`ladybug_node_ids` / `falkordb_node_ids` 为 `--only` 端点存在性探测，
  FalkorDB 走「属性 `` `:ID(<Label>)` `` → 回退 `id(n)`」两段探测，`id(n)` 出现数字内部 id 时
  返回 `None`（无法可靠校验，不等同空集），见 [graph.md](graph.md)）；
  未传时置 `available: false` + 未查询原因；任何失败降级为 `available: false` + `reason`，
  不抛异常、不改退出码
- 报告默认写入 `<output>/import-report.json`（`--report` 可覆盖），字段契约见 [cli.md](cli.md#校验报告import-reportjson)
- 增量分类口径：新增=键不存在 / 更新=键存在但值变化 / 跳过=键存在且值相同（值按字符串比较，NaN 视为空串）；由 `metadata.repository.ChangeSet` 承载，`take_changes()` 取用并清零（`import-delta.json` 机制已退役）
- 校验口径：`duplicate_node_ids` = 同一节点 CSV 内 `:ID(...)` 重复；`missing_required` = 节点缺 node_id 或必填属性（必填集由 `graphmodel.required_attrs` 元模型声明驱动：业务键 + `name`，属性列存在时检非空、缺列不报）、边缺端点 ID；`orphan_edges` = 边端点不在任何节点 CSV 中（空端点只计 missing_required）

---

## export.py

TDS 元数据导出编排（老路径 CLI，一类职责：把整条 TDS 管线跑成 CSV）。

```python
make_csv(output, db, workspace_uuid, datasource_file,
         relationship_file=None, metric_file=None) -> None
```

`make_csv` 产出 `PhysicalTable.csv`、`Col.csv`、`HAS_COLUMN.csv`、`Datasource.csv`、`OWNS.csv`，可选追加 `RELATES_TO.csv` 与指标相关 CSV；TDS 抽取范围来自 `datasource_file` 各条目 `filter.schemas` 的并集。四个节点先全部赋确定性 node_id，再按 PhysicalTable、Col、Datasource、Standard 的原顺序写盘并记录命令；指标边使用共享 `_remap_metric_edges`，错误仍按老路径警告并继续。结束时打印 `falkordb-bulk-insert` 复现命令。

---

## recommend_entry.py

数据标准推荐入口（老路径 CLI，另一类职责：调用推荐器产出**推荐初稿**）。被 `govio-cli meta recommend`（经 `cli/std_recommend.py`）调用。

```python
data_standard_recommend(output, db, workspace_uuid, schemas: list[str],
                        datasource_name: str) -> None
```

`schemas` 由调用方从 `Datasource.filter.schemas` 解析后传入。每 schema 落一份推荐初稿 `recommendations_<schema>.csv`（UTF-8、`index=False`，恒落盘、至少有表头），**不直写定稿边 `COMPLIES_WITH.csv`**（breaking，随 0.9.0；原 `csv_dir` 参数随直写一并移除）。

初稿行口径：`recommendation_score > 0` 且业务键（`column` / `recommended_standard_id`）非空，缺失行剔除并在 stdout 打印条数。初稿 13 列：前两列 `:START_ID(Col)` / `:END_ID(Standard)` 与 `COMPLIES_WITH.csv` 表头逐字同构，由 `node_id.make_id` 按 `meta meta` 赋 ID 的同口径业务键确定性生成（与 `Col.csv` / `Standard.csv` 的 `:ID(...)` 必然一致）；其余 11 列为 `batch_recommend` 输出原形状（业务键、注释、类型、推荐标准名、得分、Top-N 候选 JSON）。人工定稿 = 审阅后保留确认行前两列 → 另存 `COMPLIES_WITH.csv` → `meta graph` 导入（指引文案见 `cli/std_recommend.py`）。

`data_standard_recommend` uses custom weights: `table=0.25, name=0.35, comment=0.25, type=0.05, numeric=0.10`.
