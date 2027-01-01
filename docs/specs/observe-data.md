# govio.observe_data -- Data Observation Module

Data exploration, comparison, charting, and relationship inference for loaded DataFrames.

## 分层结构（core 与 tools）

`observe_data` 分两层：`core/` 是业务内核，`tools/` 是面向 CLI / Agent 的适配薄层；包根的 `config.py` 提供两层共用的数据源配置类型。

### core —— 业务内核

| 模块 | 公开符号 | 职责 |
|---|---|---|
| `observe_store.py` | `ObserveStore`、`DataFrameInfo`、`Manifest` | parquet 落盘的 DataFrame 存储（`store` / `get` / `list` / `release` / `exists`）与 manifest 读写（`load` / `save` / `add` / `remove`） |
| `database.py` | `DatabaseManager`、`_resolve_sqlalchemy_target` | 多数据源连接与只读 SQL 执行（`datasources` 只读属性 / `get_engine` / `execute_sql` / `ping` 连接测试程序化入口）、URL scheme 归一（URL 对象进 / URL 对象出，运行期不产生明文密码 URL 字符串） |
| `comparator.py` | `TableComparator` | 结构比对与数据比对（`compare_schema` / `compare_data` / `compare`），数据比对用 datacompy `Compare` |
| `explorer.py` | `RelationExplorer` | 外键推断与列名相似度（`infer_foreign_keys` / `find_column_similarity` / `explore`） |
| `profiler.py` | `DataFrameProfiler`、`resolve_max_rows`、`infer_logical_type` | 画像证据推断（候选键 / 精确 FD / NULL 率 / distinct / 扇出 / 类型长度 / 量级，只出证据不出结论） |
| `visualizer.py` | `RelationVisualizer` | 关系图数据生成（`to_networkx` / `to_json` / `visualize`） |
| `chart.py` | `render_chart`（内部 `_setup_font`） | matplotlib 渲染 bar/line PNG，含中文字体回退 |

内核不感知命令行：不解析 argv、不打印、不 `sys.exit`。错误以异常传播（如 `DatabaseManager` 数据源不存在时的 `ValueError`），或交由调用方按返回值判断（`ObserveStore.get` 未命中返回 `None`、`release` 返回 `bool`）；只有 `render_chart` 自己返回 `{'success', 'output' | 'error'}` 结构。

### config.py —— 两层共用的配置类型

`DataSourceConfig`（`url` / `connect_args` / `encrypted_password`）是内核的输入类型，`sqlalchemy_url` 属性委托 `govio.crypto.resolve_credential`（凭据「解密回填」单点，见 [config.md](config.md#凭据单点与解析规则goviocrypto)）返回 SQLAlchemy URL 对象（密码已回填、str/repr 自动打码），兼容 `DataSourceConfig(url="mysql://u:p@h/db")` 明文直构；脱敏 URL 缺 `encrypted_password` 或解密失败抛可读 ValueError。历史的 JSON 读取器 `load_config`/`Config`（生产链路零调用）已删除（owner 决策 2）；CLI 实际走 `cli/config.py` 的 `ConfigManager`，在 `cli/observe.py` 的 `get_db_manager()` 里把 `datasources` 段逐条转成 `DataSourceConfig`。

### tools —— CLI / Agent 适配薄层

| 模块 | 函数 | 依赖的内核符号 |
|---|---|---|
| `list_dataframes.py` | `list_dataframes(store)` | `ObserveStore.list` |
| `list_datasources.py` | `list_datasources(db_manager)` | `DatabaseManager`（现状：直接读其 `_datasources` 属性） |
| `load_dataframe.py` | `load_dataframe(store, db_manager, datasource, name, sql)`、`load_from_memory(store, name, sql)` | `DatabaseManager.execute_sql` + `ObserveStore.store`；`load_from_memory` 自建内存 DuckDB 并注册已存储的表 |
| `release_dataframe.py` | `release_dataframe(store, name)`、`release_all_dataframes(store)` | `ObserveStore.get` / `release` / `list` |
| `visualize_relations.py` | `visualize_relations(relations)` | `RelationVisualizer.visualize`（先归一 `column_similarity` 记录的字段名） |

薄层三条约定：

- 入参是调用方已构造好的内核对象（`ObserveStore` / `DatabaseManager`）；薄层不读配置、不建连接
- 返回值统一为 `dict`，失败用 `{'success': False, 'error': ...}` 表达，不抛异常、不决定退出码
- 只做入参整形与结果整形，不新增业务规则（阈值、比对算法、落盘格式都在 `core/`）

### 调用方向

```
cli/observe.py
├── 构造内核对象：ObserveStore、DatabaseManager（get_db_manager + DataSourceConfig）
├── 薄层路径：info / load / release / visualize-relations  →  observe_data.tools.*  →  observe_data.core.*
└── 直连内核：compare → TableComparator，explore → RelationExplorer，chart → render_chart
```

- `tools/` → `core/` 单向依赖；`core/` 不 import `tools/`，两层都不 import `govio.cli`
- 退出码、stdout/stderr 的 JSON 形状、`❌` 提示等 CLI 契约只由 `cli/observe.py` 决定（见下文「失败语义与退出码」与 `docs/specs/cli.md`）
- 新增 Agent 可调用动作优先加薄层函数以复用结构化返回；纯算法与存储能力放 `core/`

---

## Config

`observe_data/config.py`

```python
@dataclass
class DataSourceConfig:
    url: str
    connect_args: dict[str, Any] = field(default_factory=dict)
    encrypted_password: str | None = None  # Encrypted password from config

    @property
    def sqlalchemy_url(self) -> URL:
        """委托 crypto.resolve_credential 返回 URL 对象（密码已回填，str/repr 自动打码）"""
```

明文 URL 直构（`DataSourceConfig(url="mysql://u:p@h/db")`，tests 既有用法）与 onboard 落盘形态（脱敏 `***` + `encrypted_password`）均由 `sqlalchemy_url` 统一解析为 URL 对象；运行期不再产生明文密码 URL 字符串。

---

## ObserveStore

`core/observe_store.py`

File-backed DataFrame storage using parquet files.

`pandas` is imported on demand (only when reading/writing parquet); manifest listing (`list()`, `exists()`, `release()`) runs without pandas loaded.

### Constants

```python
OBSERVE_DIR = Path(".govio/observe")
DATAFRAMES_DIR = OBSERVE_DIR / "dataframes"
MANIFEST_FILE = OBSERVE_DIR / "manifest.json"
```

### Data Structures

```python
@dataclass
class DataFrameInfo:
    name: str
    datasource: str
    sql: str
    file: str
    loaded_at: str
    rows: int
    columns: int
    column_info: list[dict]

@dataclass
class Manifest:
    version: str = "1.0"
    dataframes: dict[str, dict[str, Any]]
```

### Methods

```python
store(name, df, datasource, sql) -> DataFrameInfo   # Save parquet + manifest
get(name) -> pd.DataFrame | None                     # Load from parquet
list() -> list[DataFrameInfo]                         # List all stored
release(name) -> bool                                 # Delete parquet + manifest entry
exists(name) -> bool
_mutate(mutator) -> Any                               # 持锁 载-改-存 manifest（内部）
```

并发契约（崩溃安全写）：

- manifest 更新经 `manifest.lock` advisory 锁做**载-改-存**（防并行丢更新），
  落盘为 `tempfile + os.replace` 原子替换（读者永不见半态）；
- parquet 同样原子替换（`.df-*.parquet.tmp` → 目标文件）；
- 原子替换与读取均带退避重试（`govio.fsutil`：Windows 下替换/读取瞬间的
  句柄竞争抛 PermissionError，重试覆盖）；
- `Manifest.save()` 本身也原子；锁文件留存最后持有者（pid/host/时间）供诊断。

---

## DatabaseManager

`core/database.py`

Multi-datasource database connection manager.

### Constructor

```python
DatabaseManager(datasources: dict[str, DataSourceConfig])
```

- DuckDB URLs: `duckdb://path` -- supports file and directory modes（duckdb 分支不走 SQLAlchemy，仍用字符串路径；duckdb 判定与路径提取直接读 `config.url` 不经解密——已知变化：带损坏 `encrypted_password` 的 duckdb 条目旧版（resolved_url 先解密）报解密失败，现按文件路径正常连接，PR #39 评审判定 arguably 更合理，记录不改）
- Other URLs: SQLAlchemy engines（`config.sqlalchemy_url` 取 URL 对象，scheme 经 `_resolve_sqlalchemy_target` 归一后 `create_engine(URL 对象, connect_args=...)`，运行期无明文密码 URL 字符串进入 create_engine；报错经 `mask_password` 兜底脱敏）
- Connections are lazy: the constructor only records configs, each datasource is connected on first `execute_sql` / `get_engine` call (`_ensure(name)`). Listing datasources never opens a connection.
- `duckdb` / `sqlalchemy` / `pandas` are imported on demand, not at module import.

### URL Scheme Normalization

```python
_resolve_sqlalchemy_target(url: URL) -> tuple[URL, dict[str, Any]]
# URL 对象进 / URL 对象出（scheme 改写用 url.set(drivername=...)，密码随对象保留）；
# 返回 (归一后的 URL 对象, 追加的 connect_args)；其余 URL 原样返回
```

| Config URL scheme | 实际连接 | 说明 |
|---|---|---|
| `duckdb://` | duckdb 原生连接 | 文件 / 目录两种模式，不走 SQLAlchemy |
| `mysql://` | `mysql+pymysql://` | 归一到 pymysql（默认 mysqldb 驱动未安装） |
| `mysql+pymysql://` | 同左 | 原样 |
| `postgresql://` / `postgres://` | `postgresql+psycopg://` | 归一到 psycopg3 |
| `postgresql+psycopg://` | 同左 | 原样 |
| `trino://` | trino.sqlalchemy 方言（trino-python-client 自带） | 原样；URL 含密码时方言自动构造 BasicAuthentication |
| `trino+http://` | `trino://` + `connect_args.http_scheme="http"` | HTTP；`config.connect_args` 同名键优先 |
| `trino+https://` | `trino://` + `connect_args.http_scheme="https"` | HTTPS；`config.connect_args` 同名键优先 |

### Methods

```python
get_engine(datasource: str) -> Engine      # Raises ValueError if not SQLAlchemy
execute_sql(datasource: str, sql: str) -> pd.DataFrame  # DuckDB 或 pandas.read_sql（统一执行路径）
ping(datasource: str) -> ConnectionTestResult  # 连接测试程序化入口（round10 P2；不建 CLI 子命令）
```

`ping` 是已落盘数据源的连接测试薄封装：复用凭据单点（`config.sqlalchemy_url` →
`crypto.resolve_credential` 解密回填 URL 对象；duckdb 无凭据，字符串 URL 直传，
与 `_ensure` 分支口径一致）+ `govio.dbtest.test_connection` 实测。每次独立建连
即弃，不进 `_engines`/`_duckdb_conns` 缓存；凭据解析失败收敛为 `ok=False` 可读
结果（不抛堆栈）；数据源不存在抛 `ValueError`（与 `execute_sql` 契约一致）。
CLI 面的配置前测试走 `onboard --test-datasource`（只测不落盘，见 cli.md）；
`observe` 命令组不提供 ping/test 子命令（round10 nonGoal）。

mysql / postgresql / trino 的查询执行统一走 SQLAlchemy 引擎 + `pandas.read_sql`，`load_dataframe` 无需按后端分支；trino 的 http_scheme / 证书等高级连接参数可经 `config.connect_args` 透传（合并时 config 显式配置优先）。

并发契约（数据源只读）：`execute_sql` 执行前经 `core/sql_guard.ensure_readonly_sql`
白名单校验（仅 SELECT/WITH/SHOW/DESCRIBE/EXPLAIN/VALUES 等只读语句；词级黑名单
拦 WITH 前缀夹带写语句，fail-closed）；mysql/postgresql 会话另设只读事务
（尽力而为）。DuckDB 文件连接 `read_only=True`，被外部写进程占用时抛
`GovioLockFatal`（退出码 6）。`load_from_memory` 的内存查询同样经白名单校验。

---

## govio.dbtest —— 连接测试标准化（基座层）

`src/govio/dbtest.py`（与 `dburl.py`/`crypto.py` 同层的根级共享模块，round10 P2）

配置前验证数据库连通性的标准功能，三处复用：`onboard --test-datasource`
（只测不落盘）、onboard 交互流（添加数据源后即测）、`DatabaseManager.ping`。

```python
@dataclass(frozen=True)
class ConnectionTestResult:
    ok: bool        # 连接可用且 SELECT 1 探测通过
    message: str    # 一行可读消息（已脱敏；失败时不含明文密码与异常堆栈）

test_connection(
    url: str | URL,                      # 字符串或 SQLAlchemy URL 对象
    password: str | None = None,         # 优先于 URL 内嵌密码（URL.set 回填）
    connect_args: dict | None = None,    # 透传驱动；用户显式键优先于超时注入
    timeout: int = 10,                   # 连接超时秒数（尽力注入）
) -> ConnectionTestResult                # 不抛异常，一切失败收敛为 ok=False
```

方言口径（尽力而为，均在 message 中如实标注）：

| 源 | 建连方式 | 超时注入 |
|---|---|---|
| `duckdb://` | 单独路径（不走 SQLAlchemy）：文件/目录存在性校验 + `read_only` 打开 + `SELECT 1`；目录模式为内存连接 + `file_search_path`（与 `_ensure` 口径一致）；路径不存在 / 被外部进程占用分别可读报错（锁冲突经 `errors.translate_lock_error` 转译，未命中锁文案兼容表时回退引擎原始消息） | 不适用（本地文件） |
| `mysql://` / `postgres(ql)://` | scheme 归一复用 `_resolve_sqlalchemy_target`，`create_engine(URL 对象).connect()` + `SELECT 1` | `connect_args.connect_timeout`（秒） |
| `trino://` / `trino+http(s)://` | 同上（`trino+http(s)` 归一为 `trino://` + `http_scheme`） | 探测驱动 `Connection` 签名注入 `request_timeout`（旧版回退 `timeout`），签名探测失败则不注入。**单请求口径**：HTTP 客户端（urllib3）对连接失败内部重试，不可达主机总耗时可达 ≈timeout×3（默认 10s → 最长 ~30s） |

行为约定：

- 报错分类：「连不上」（建连失败 / URL 不合法 / 类型不支持）与「连上但探测
  语句失败」（如有连接权但无 SELECT 权的受限账号）；trino 方言 `connect()`
  惰性（HTTP 无握手），主机不可达/认证失败在探测时才抛错，按异常类型
  （TrinoConnectionError/TrinoAuthError）归入「连不上」；
- 超时注入被驱动拒绝（TypeError）时移除超时键重试，message 如实标注：重试
  建连成功为「超时参数 xx 被驱动拒绝，实际以无超时连接」，仍失败则只陈述
  「超时参数 xx 被驱动拒绝，已移除后重试」（用户非法 connect_args 同样抛
  TypeError，不把失败误归因超时注入）；
- 凭据纪律（N1 FRD §4）：异常经 `crypto.mask_password` 收敛为一行脱敏消息
  （剥 SQLAlchemy 背景链接尾缀），URL 以 `render_as_string(hide_password=True)`
  展示，明文密码不进任何出参；
- 每次测试独立建连即弃（`conn.close()` + `engine.dispose()`），不做连接池复用；
- 仅支持平台四源类型（`dburl.scheme_to_source` 分发表），其余 scheme 可读拒绝；
- sqlalchemy / duckdb / trino 均函数内导入（与 crypto.py 同口径，基座层不新增
  模块级第三方依赖）；`_resolve_sqlalchemy_target` 函数内导入避免与
  database.py（ping 反向 import 本模块）的模块级循环依赖。

---

## TableComparator

`core/comparator.py`

DataFrame comparison using datacompy.

```python
compare_schema(source, target) -> dict
# Returns: match (bool), source_columns, target_columns, common_columns, source_only, target_only

compare_data(source, target, join_columns) -> dict
# Uses datacompy Compare. Returns: report (str)

compare(source, target, join_columns) -> dict
# Combines schema + data comparison
```

---

## RelationExplorer

`core/explorer.py`

Relationship inference between DataFrames.

```python
find_column_similarity(df1, df2) -> list[dict]
# SequenceMatcher threshold > 0.7
# Returns: [{'column', 'match_column', 'similarity'}]

infer_foreign_keys(source_df, source_name, target_df, target_name) -> list[dict]
# Matches _id/id suffix columns, checks value overlap > 0.5
# Returns: [{'source_table', 'source_column', 'target_table', 'target_column', 'confidence'}]

explore(dataframes: dict[str, pd.DataFrame]) -> dict
# Runs FK inference + column similarity on all pairs
# Returns: {'foreign_keys': [...], 'column_similarities': [...]}
```

`infer_foreign_keys` 先确认两侧都有非空值才计算 overlap 比率；任一侧为空（含全 NULL）直接返回无关系，阈值与 confidence 口径不变。

---

## DataFrameProfiler

`core/profiler.py`

画像证据推断（FRD `docs/tasks/N2-explore-profiling/FRD.md`）：从 DataFrame 实际数据产出**证据**（evidence token + confidence），供 govio-model 逆向流水线回填；不产出「这是主键 / 这是外键」式结论，不做名称相似度启发式。只读 DataFrame，不写任何数据源。

```python
resolve_max_rows() -> int
# 环境变量 GOVIO_OBSERVE_PROFILE_MAX_ROWS（默认 1000）；非法值回落默认并 logging 告警

infer_logical_type(series) -> str
# 值推断逻辑类：integer/float/string/boolean/decimal/datetime/date/mixed/empty

DataFrameProfiler(max_group_ratio=0.5, max_rows=1000)
profile(df) -> dict            # 单表画像（下述输出结构）
profile_tables(dfs) -> dict    # {df_name: 表画像}
```

### 输出结构（stdout 包在 `{"success": true, "tables": {...}}` 信封内）

每表一段：`row_count`（全表行数）、`scanned_rows`（实际扫描行数）、`truncated`、`pair_evidence_skipped`、`columns`（列证据数组）、`candidate_keys`、`functional_dependencies`、`fk_fanout`。列证据字段：`name` / `dtype`（值推断逻辑类）/ `inferred_type`（SQL/DDL 类型名，如 `varchar(3)`、`numeric(5,2)`、`timestamp`；全 NULL / 无值列 `dtype=empty` 时为 null）/ `nullable` / `null_count` / `null_rate` / `cardinality`（非 NULL distinct 数）/ `cardinality_ratio` / `string_length`（仅字符串列 `{min,max}`，否则 null）/ `precision_scale`（仅 decimal 列 `{precision,scale}`，否则 null）/ `enum_values` / `evidence` / `confidence`。完整 JSON 样例见 FRD §4；实际输出样例（截取 columns 一条）：

```json
{
  "success": true,
  "tables": {
    "t_demo": {
      "row_count": 6,
      "scanned_rows": 6,
      "truncated": false,
      "pair_evidence_skipped": false,
      "columns": [
        {
          "name": "zip",
          "dtype": "string",
          "inferred_type": "varchar(1)",
          "nullable": false,
          "null_count": 0,
          "null_rate": 0.0,
          "cardinality": 3,
          "cardinality_ratio": 0.5,
          "string_length": {"min": 1, "max": 1},
          "precision_scale": null,
          "enum_values": [
            {"value": "1", "count": 2, "ratio": 0.333333},
            {"value": "2", "count": 2, "ratio": 0.333333},
            {"value": "3", "count": 2, "ratio": 0.333333}
          ],
          "evidence": ["explore:null_rate=0.0", "explore:cardinality=3"],
          "confidence": 1.0
        }
      ],
      "candidate_keys": [
        {"columns": ["id"], "evidence": "explore:unique", "confidence": 1.0, "truncated": false}
      ],
      "functional_dependencies": [
        {"determinant": ["zip"], "dependent": "city", "violating_groups": 0,
         "determinant_groups": 3, "evidence": "explore:fd=zip->city",
         "confidence": 1.0, "truncated": false}
      ],
      "fk_fanout": [
        {"column": "id", "distinct_group_count": 6, "max_group_size": 1,
         "max_group_share": 0.166667, "evidence": "explore:fanout=id",
         "confidence": 1.0, "truncated": false}
      ]
    }
  }
}
```

### 证据语义（给证据不给结论）

- **token 口径**：evidence token 仅保证 `[A-Za-z0-9_-]` 列名可解析；列名含 `,`、`->`、空格等字符时 token 仅作标记，消费端以结构化字段（`determinant` / `dependent` / `columns` / `name`）为权威
- **候选键**：取值唯一且永不为空的**最小**列组（≤ `MAX_KEY_SIZE`），token `explore:unique`；含 NULL 或键超集（已含更小的键）不报
- **精确 FD**：无违例组才报（组内被决定列取值唯一，NaN 计为一个值——组内 NULL 与非 NULL 混合计为违例，组内全 NULL 不违例），token `explore:fd=zip->city`（复合决定子 `explore:fd=a,b->c`）。支持度阈值 `max_group_ratio`（默认 0.5）= 决定子 distinct 组数 / 扫描行数 ≤ 阈值，防近唯一列伪造成「决定一切」的 FD。剔除：含 NULL 的决定子、常量列（决定子与被决定两边都不参与）、键与键超集（组数 == 扫描行数）、非最小决定子（真子集已决定该列，一律按全量扫描重算真子集，不复用任何截断子集结果）；MAX_GROUPS 超限的决定子**不报任何 FD**（宁缺勿假：截断子集上的 0 违例不能作全量证据）
- **NULL 率 / distinct**：每列 token `explore:null_rate=0.0` / `explore:cardinality=40`；基数 ≤ `MAX_ENUM_VALUES` 的列出 `enum_values`：`[{value, count, ratio}]`（count 降序、同 count 按值升序，NULL 不入枚举，`ratio = count/scanned_rows`），否则 null；非有限浮点值（inf / -inf / nan）以字符串 `"inf"` / `"-inf"` / `"nan"` 输出，保证严格可解析 JSON
- **类型 / 长度推断**：`dtype` = 值推断逻辑类；`inferred_type` = SQL/DDL 类型名（长度 / 精度并入），`dtype=empty`（全 NULL / 无值列）时为 null（不误导为 text）；`string_length` 仅字符串列（bytes 按字节长度，enum 值经 `str()` 字符串化）、`precision_scale` 仅 decimal 列（precision/scale 从值推断，同 Shape `_type`；float 的 `str(float)` 十进制展开是噪声，置 null）
- **FK 扇出**：严格命名口径 FK 候选列（列名以 `_id` 结尾或整列名 `id`；只圈证据输出范围，不是 FK 判定）按**非 NULL** 值分组的 `distinct_group_count` / `max_group_size` / `max_group_share`（= max_group_size / scanned_rows），token `explore:fanout=order_id`；条目字段 `max_group_share` 与 FD 支持度阈值参数 `max_group_ratio`（构造参数 / CLI `--max-group-ratio`）不同名不同义
- **量级**：`row_count` / `scanned_rows`

### 规模上限与截断

| 常量 | 值 | 语义 |
|---|---|---|
| `MAX_KEY_SIZE` / `MAX_DETERMINANT` | 2 | 候选键列组 / FD 决定子最大列数 |
| `MAX_COLUMNS_FOR_PAIRS` | 50 | 列数超限不出组合证据（复合键、多列决定子），表级 `pair_evidence_skipped: true` 标注，单列证据照出 |
| `MAX_GROUPS` | 100_000 | 决定子分组数上限，超出该决定子不报任何 FD（宁缺勿假，不复用截断子集判违例 / 最小性） |
| `MAX_GROUP_RATIO` | 0.5 | FD 支持度阈值（CLI `--max-group-ratio` 可调，区间 (0, 1]） |
| `MAX_ENUM_VALUES` | 20 | `enum_values` 输出的最大基数 |
| `DEFAULT_MAX_ROWS` | 1000 | 画像扫描行数上限（`GOVIO_OBSERVE_PROFILE_MAX_ROWS` 可配） |

行数 > 上限：只扫前 N 行，表级 `truncated: true`；全部证据 `confidence = 0.5`（样本证据 ≠ 精确），候选键 / FD / 扇出条目另带 `truncated: true`；`row_count` / `scanned_rows` 如实标注，全量精确判定需显式调高上限。正常扫描与 0 行扫描共用同一返回字段结构；0 行时三个推断数组为空且不调用推断逻辑。confidence 契约：全量精确成立 1.0，截断样本 0.5。

---

## RelationVisualizer

`core/visualizer.py`

Converts relation data to graph/JSON formats.

```python
to_networkx(relations) -> nx.DiGraph     # Directed graph with edge attributes
to_json(relations) -> dict               # {'nodes': [...], 'edges': [...]}
visualize(relations) -> dict             # Alias for to_json()
```

---

## Chart Renderer

`core/chart.py`

Generates PNG charts from DataFrames.

```python
render_chart(df, chart_type, x_col, y_col, output_path) -> dict
```

### Parameters

| Parameter | Type | Description |
|---|---|---|
| `df` | `pd.DataFrame` | Source data |
| `chart_type` | `str` | `"bar"` or `"line"` |
| `x_col` | `str` | X axis column (category/time) |
| `y_col` | `str` | Y axis column (numeric, single series) |
| `output_path` | `str` | Output PNG file path |

### Returns

```json
{"success": true, "output": "/abs/path/to/chart.png"}
```

or `{"success": false, "error": "..."}` on failure.

### Features

- Bar chart and line chart support (single series)
- Chinese font fallback chain: Noto Sans CJK SC / WenQuanYi Zen Hei / SimHei / Microsoft YaHei / Arial Unicode MS
- Negative number display fix

---

## Tool Functions

`observe_data/tools/`

| Function | Input | Returns |
|---|---|---|
| `list_dataframes(store)` | `ObserveStore` | `{'dataframes': [{name, rows, columns, column_info}]}` |
| `list_datasources(db_manager)` | `DatabaseManager` | `[{name, driver, url}]` |
| `load_dataframe(store, db_manager, datasource, name, sql)` | mixed | `{'success': True/False, ...}`；失败时 `{'success': False, 'error': ...}`（ValueError 原文透传，其余包 `SQL 执行错误: ...`） |
| `load_from_memory(store, name, sql)` | `ObserveStore` | Loads all registered DataFrames into in-memory DuckDB, executes SQL, stores result. Returns `{'success': True/False, ..., source_tables: [...]}`；失败时 `{'success': False, 'error': ...}`。store 允许为空：自包含 SQL（`read_csv` / `parquet_scan` / 常量 SELECT）直接执行（`source_tables: []`）；引用未注册表时 DuckDB 报错包装为 `引用的 DataFrame 'x' 未加载或已释放`（issue #36，不再有空 store fail-fast 守卫） |
| `release_dataframe(store, name)` | `ObserveStore` | `{'success': True/False}` |
| `release_all_dataframes(store)` | `ObserveStore` | `{'success': True, 'released': [], 'count': int}` |
| `visualize_relations(relations)` | list or dict | `{'success': True, 'nodes': [], 'edges': []}` |

---

## CLI Subcommands

| Command | Arguments | Description |
|---|---|---|
| `info` | `--datasource`, `--df`, `--name NAME [--rows N]` | Query datasource/DataFrame info (unified command) |
| `load` | `--name`, `(--datasource\|--memory)`, `--sql`, `-o OUTPUT` | Load DataFrame from DB or memory DuckDB |
| `release` | `--name NAME` or `--all` | Release DataFrames |
| `compare` | `--source`, `--target`, `--join-columns COLS` | Compare two DataFrames |
| `explore` | `--dataframes` (optional) | Explore relationships |
| `profile` | `--dataframes` (optional), `--max-group-ratio F` (optional) | Profile DataFrame evidence (uniqueness/FD/nulls/fanout) |
| `visualize-relations` | `--relations-file FILE` | Generate visualization |
| `chart` | `--name`, `--type bar\|line`, `--x`, `--y`, `-o OUTPUT` | Generate PNG chart |

### 失败语义与退出码（全部 observe 子命令）

`tools/` 薄层保持 `{'success': True/False, 'error': ...}` 契约不变（向后兼容）：`load_dataframe` / `load_from_memory` / `release_dataframe` / `visualize_relations` 失败时均返回 `{'success': False, 'error': ...}`；`core/chart.py` 的 `render_chart` 虽不属薄层，同样按该契约返回 dict。

CLI 层统一把失败转换为退出码 1（与 load 一致）：`success: false`、DataFrame 不存在、参数非法（如 `--rows` 负数、release 同时给 `--name` 与 `--all`）、文件不存在、比对/探查/渲染执行错误、后端异常 → stdout 仍输出结果 JSON（含 `error` 字段，既有字段不变），另向 stderr 打印 `❌ {error}` 并以退出码 1 结束；成功（含 0 行结果、空关系列表、`released: []` 等空结果）退出 0。未预期异常由 `observe()` 入口兜底为 `❌ 执行失败: ...` + 退出码 1（不裸奔 traceback）。详见 `docs/specs/cli.md`「退出码契约（observe 全部子命令）」。
