# govio.cli -- Command Line Interface

Entry point: `govio-cli` -> `govio.cli:main`

## main.py

Uses `argparse` with subparsers:

| Subcommand | Description |
|---|---|
| `onboard` | Interactive setup wizard; non-interactive graph backend config (`--backend`), datasource add/remove via flags, and connection test (`--test-datasource`, test-only) |
| `backend` | Display current graph backend type |
| `query -c QUERY` | Knowledge graph query (Cypher or Python) |
| `meta` | Knowledge graph maintenance command group |
| `observe` | Data table observation command group |
| `sql` | Metric SQL assembly command group |
| `-V/--version` | Show package version |

### Lazy imports (startup speed)

Heavy modules are imported on demand so fast paths (`-V`, `backend`, `observe info`) start in ~0.1s:

- Subcommand modules (`onboard` / `query` / `meta` / `observe` / `sql`) are imported inside `main()`'s dispatch branch, not at module top level
- `govio/__init__.py` and `govio/metadata/__init__.py` expose their API via PEP 562 `__getattr__` lazy exports (`from govio import FalkorDBGraph` etc. still works)
- `observe.py` imports `render_chart` (matplotlib), `visualize_relations` (networkx), `load_dataframe` (duckdb) inside the matching `cmd_*` function

---

## ConfigManager

`config.py`

Manages `~/.govio/config.yaml`. Auto-migrates plaintext passwords to encrypted storage.

### Constructor

```python
ConfigManager(config_path: Path | None = None)  # Default: ~/.govio/config.yaml
```

### Methods

```python
exists() -> bool
load() -> dict[str, Any]              # Raises FileNotFoundError; auto-encrypts plaintext passwords
save(config: dict[str, Any]) -> None  # YAML with unicode support（advisory lock + tempfile/os.replace 原子写，防并行写丢更新）
validate(config: dict[str, Any]) -> bool  # Raises ValueError on issues
```

### Validation Rules

- `graph`: required section
- `graph.backend`: required, `"falkordb"` or `"ladybug"`
- `graph.falkordb.host/port/graph`: required if backend is falkordb
- `graph.ladybug.db_path`: required if backend is ladybug
- `datasources.*`: optional, each entry must have `url` key

---

## onboard.py

Interactive setup wizard + non-interactive graph backend / datasource management.

### Routing (dispatch in main.py)

1. `--test-datasource` given → connection-test entry (`onboard_test_datasource_cli`): test-only, never touches config; mutually exclusive with every read/write flag, takes precedence over all other routes
2. `--backend` given (or any backend-specific flag `--db-path/--host/--port/--graph`) → non-interactive graph backend config (`onboard_graph_cli`), combinable with `--add-datasource`/`--remove-datasource` in one process with a single `save()`
3. `--add-datasource`/`--remove-datasource` without `--backend` → `onboard_datasource_cli` (unchanged)
4. `--url/--password/--connect-args/--overwrite` without `--add-datasource` → error (unchanged)
5. otherwise → interactive wizard `onboard()` (unchanged)

Without `--backend` and graph flags, behavior is byte-for-byte the pre-0.8.0 contract (zero regression).

### Interactive wizard behavior

- No config: prompts for graph backend (falkordb/ladybug), then datasource add/delete/edit loop
- Existing config with graph backend: offers "skip backend, edit datasources only"; otherwise asks before overwriting
- Datasources-only config (created via `--add-datasource`): configures graph backend while preserving existing datasources
- Adding a datasource (`prompt_datasource_config`): after collecting name/URL/connect_args, the connection is **tested once automatically** (`govio.dbtest.test_connection`) before saving — success prints a single `✅` line (no extra prompts); failure prints the masked one-line error, then offers retry, or asks whether to save anyway (default **no**); abandoning leaves the datasource unsaved（放弃不落盘）

### Non-interactive graph backend flags

| Flag | Description |
|---|---|
| `--backend {ladybug,falkordb}` | Configure graph backend non-interactively (no questionary prompts, idempotent) |
| `--db-path PATH` | ladybug DB file (default `~/.govio/ontology.lbdb`; requires `--backend ladybug`) |
| `--host HOST` | falkordb host (default `localhost`; requires `--backend falkordb`) |
| `--port PORT` | falkordb port (default `6379`, digits only; requires `--backend falkordb`) |
| `--graph NAME` | falkordb graph name (default `ontology`; requires `--backend falkordb`) |

Semantics: the `graph` section is **upserted** (existing `graph` overwritten), `datasources` is preserved untouched, and the whole run (graph + optional datasource add/remove) is a **single `save()`**. No confirmation prompts in non-interactive mode. The generated `graph` section is identical to `prompt_graph_config()` output.

Errors print `错误: ...` to stderr and exit 1: flag/backend mismatch (`--host 需配合 --backend falkordb`), non-numeric port. Ruling (FRD §5): `--backend` combined with `--remove-datasource` is **allowed** — graph backend is configured first, then the datasource is removed, one `save()` total.

```bash
govio-cli onboard --backend ladybug
govio-cli onboard --backend ladybug --db-path /data/ontology.lbdb
govio-cli onboard --backend falkordb --host db.example --port 6379 --graph ontology
govio-cli onboard --backend ladybug --add-datasource mydb --url "duckdb:///x.db" --overwrite
```

### Non-interactive datasource flags

| Flag | Description |
|---|---|
| `--add-datasource NAME` | Add datasource (requires `--url`) |
| `--remove-datasource NAME` | Delete datasource |
| `--url URL` | Connection URL, e.g. `mysql+pymysql://user:pass@host:3306/db` (password auto-masked + Fernet-encrypted) |
| `--password P` | Password provided separately (the `--url` must not embed one **and must contain userinfo `@username`** — a username-less URL is rejected since a password backfilled via `URL.set(password=...)` is silently dropped by str/render（PR #39 评审 Finding 1 口径）): the URL is stored as-is (no password slot) and the password is Fernet-encrypted into `encrypted_password`; backfilled at connect time via `URL.set(password=...)` in `govio.crypto.resolve_credential`（percent-encoding 由 SQLAlchemy 处理，特殊字符密码无需手工编码） |
| `--connect-args KEY=VALUE` | Repeatable extra connection args (values coerced to bool/int/float) |
| `--overwrite` | Replace existing datasource with the same name |

Errors exit with code 1; adding a datasource never touches other config sections.

```bash
govio-cli onboard --add-datasource prod --url "mysql+pymysql://user:pass@host:3306/db" --connect-args charset=utf8mb4 --connect-args timeout=30
govio-cli onboard --add-datasource staging --url "postgresql://user@host:5432/db" --password secret
govio-cli onboard --remove-datasource staging
```

### Connection test flag (`--test-datasource`, test-only)

| Flag | Description |
|---|---|
| `--test-datasource` | Non-interactive connection test（只测不落盘）: requires `--url`, optional `--password`（URL 不含密码时）/ `--connect-args`; success prints `✅` + exit 0, failure prints `❌` + masked one-line reason + exit 1 |

Ruling (round10 owner decision 1): an independent test entry that never combines with the saving semantics of `--add-datasource`. Mutually exclusive with `--add-datasource`/`--remove-datasource`/`--backend` and backend-specific flags `--db-path`/`--host`/`--port`/`--graph`, plus `--overwrite`; `--url` is mandatory; with `--password`, the URL must not embed a password **and must contain userinfo `@username`**（same checks as `_apply_add_datasource`, incl. the PR #39 userinfo validation — a username-less URL is rejected with `URL 不含用户信息(@)…`, unparseable URLs fail readable via `mask_password`-guarded `URL 格式无效…`）. Never reads or writes `config.yaml` (byte-identical after both success and failure runs). Connection semantics are delegated to `govio.dbtest.test_connection`（default 10s timeout, dialect-specific best-effort injection; error categories「连不上」vs「连上但探测语句失败」; all messages masked via `mask_password` — see [observe-data.md](observe-data.md#goviodbtest--连接测试标准化基座层)）. Testing already-saved datasources goes through the programmatic `DatabaseManager.ping`（no CLI subcommand, round10 nonGoal）.

Risk note: `--password` via argv is visible in `ps`（same exposure as the existing `--add-datasource --password`, no new leak surface）; prefer the interactive wizard for password entry.

```bash
govio-cli onboard --test-datasource --url "mysql+pymysql://user:pass@host:3306/db"
govio-cli onboard --test-datasource --url "postgresql://user@host:5432/db" --password secret
govio-cli onboard --test-datasource --url "duckdb:///data/meta.duckdb"
govio-cli onboard --test-datasource --url "trino+http://user@host:8080/memory"
```

### Key Functions

```python
validate_csv_directory(csv_dir: Path) -> bool        # Checks PhysicalTable.csv exists
_coerce_scalar(value) -> Any                         # str -> bool/int/float/value
prompt_connect_args(existing=None) -> dict           # Interactive key=value input
parse_cli_connect_args(pairs) -> dict                # Parse CLI key=value pairs (raises ValueError)
_encrypt_url_password(url) -> dict                   # {url: masked, encrypted_password?}（委托 crypto.extract_and_encrypt 单点）
_validate_password_url(url) -> None                    # 独立 --password 的 URL 预检（内嵌密码 / username / 格式）
_apply_add_datasource(config, name, url, ...) -> dict    # Mutate config dict (no save; --password 校验 URL 不含密码后独立加密存储，不拼接 URL)
_apply_remove_datasource(config, name) -> None           # Mutate config dict (no save)
add_datasource(name, url, connect_args=None, password=None, overwrite=False, config_manager=None) -> dict
remove_datasource(name, config_manager=None) -> None
build_graph_config(backend, db_path=None, host=None, port=None, graph_name=None) -> dict
onboard_graph_cli(backend, db_path=None, ..., add_name=None, remove_name=None, url=None, ...) -> None
prompt_graph_config() -> dict                        # Interactive graph backend section
prompt_datasource_config(existing=None) -> dict | None
onboard_datasource_cli(add_name=None, remove_name=None, url=None, password=None, connect_args=None, overwrite=False) -> None
onboard_test_datasource_cli(url=None, password=None, connect_args=None, backend=None, db_path=None, host=None, port=None, graph_name=None, add_name=None, remove_name=None, overwrite=False) -> None  # 只测不落盘：旗标矩阵互斥校验 → test_connection → ✅ 退出 0 / ❌ 退出 1
onboard() -> None                                    # Interactive wizard entry
```

添加数据源与 `--test-datasource` 的独立密码 URL 预检共用 `_validate_password_url`：拒绝内嵌密码、缺失 username 或不合法 URL 的规则与脱敏文案一致。添加入口仍抛 `ValueError`，测试入口仍转换为 stderr 报错与退出码 1。

---

## query.py

Knowledge graph query interface.

```python
query(query_text: str | None) -> None    # Dispatches to falkordb or ladybug
cmd_falkordb(cypher, host, port, graph_name) -> None  # Validates MATCH, executes Cypher
cmd_ladybug(cypher, db_path, ...) -> None  # Validates MATCH, executes Cypher via Ladybug
output_result(data, columns=None) -> None  # 输出契约见下
_fail(message: str) -> NoReturn          # 报错文案双路输出（stdout 原文 + stderr ❌）+ sys.exit(1)
_fail_invalid_cypher(exc, *, backend=None) -> NoReturn  # 非法 Cypher：stderr ≤2 行 + 退出码 1（stdout 空），见下
```

**输出契约**（`output_result`）：

- 结果永远写 `.govio/output-<时间戳含微秒>.json`：UTF-8、JSON Lines、records 带字段名（Cypher 后端字段名来自 RETURN 别名，经 `query_with_columns()` 透传；文件是权威结果）
- stdout 摘要行：`Result output: <path> rows: N columns: [...]`，columns 经 `ensure_ascii` 转义，整行 ASCII 安全（防 bash/PowerShell 控制台编码差异破坏中文 JSON）
- 行数 ≤ `INLINE_LIMIT`（50）时 stdout 额外内联一行 JSON records（`ensure_ascii=True`，同样编码安全）
- 空结果只输出 `Data not found.`，不写文件
- `columns=None` 时位置键 `"0"`/`"1"` 兜底（两个 Cypher cmd 恒传列名，CLI 侧不再触发）

Logs to `~/.govio/logs/query_{YYYYMMDD}.log`.

### 退出码契约（query）

| 场景 | 退出码 | 输出 |
|---|---|---|
| 查询成功（有结果） | 0 | stdout 结果摘要（+内联）+ 结果文件 |
| 查询成功但结果为空 | 0 | `Data not found.`（空结果不是失败） |
| 查询执行失败（后端执行异常） | 1 | `查询执行失败: ...`（stdout 原文）+ `❌ ...` → stderr |
| Cypher 语句非法/执行错误（falkordb/ladybug） | 1 | `❌ 查询失败: <原因>` + `   提示: <提示>` → stderr（**stdout 空**），详见「非法 Cypher 错误输出契约」 |
| 连接失败（图库/数据库不可达） | 1 | `连接图库失败: ...`（stdout 原文）+ `❌ ...` → stderr |
| 参数缺失或非法（缺 `-c`、非 MATCH 查询、配置缺字段） | 1 | 报错文案（stdout 原文）+ `❌ ...` → stderr |
| 未预期异常（兜底，含 `cmd_*` 之外的 `ValueError`） | 1 | `查询执行失败: ...`（stdout 原文）+ `❌ ...` → stderr（任何路径都不裸奔 traceback） |

约定：成功 0 / 失败非 0（统一 1）。报错文案双路输出——原文（无前缀）落 stdout 供脚本/回归契约直接读取，`❌ ` 前缀行走 stderr；stdout 不出现 `❌` 前缀。**唯一例外是非法 Cypher**：它走 stderr-only（stdout 保持空），原因见下节。

### 非法 Cypher 错误输出契约

图层把两后端的执行异常统一包装为 `ValueError("Generated Cypher Statement is not valid\n{e}")`（`graph/ladybug_graph.py`、`graph/falkordb_graph.py`）。CLI 侧不再把这个 `ValueError` 抛给进程（旧口径「异常向上传播、裸甩整段 traceback」已废弃）：`cmd_ladybug` / `cmd_falkordb` 就地调 `_fail_invalid_cypher()` 归一化输出。

**输出形状（退出码 1，对 govio-map 等消费方契约不变）**：

| 通道 | 内容 |
|---|---|
| stderr | 第 1 行 `❌ 查询失败: <原因>`；有提示时第 2 行 `   提示: <提示>`（即 ≤2 行，无提示时 1 行） |
| stdout | **空**（与 `_fail` 的双路输出有意不同：非法 Cypher 是最常见的失败，stdout 保持干净，消费方只看退出码与 stderr） |
| 退出码 | 1 |

**原因清洗**（单点：`govio/graph/error_text.py` → `describe_cypher_error(exc, *, schema_path=None, backend=None) -> (原因, 提示)`）：

- 取内层真错误的首行要点，保留错误类别前缀（`Parser exception:` / `Binder exception:`）与位置 `(line: L, offset: N)`；位置单独成行时按「line+offset → 仅 offset → 仅 line」补回原因；
- 丢弃噪声行：`Generated Cypher Statement is not valid` 包裹行、`Traceback (most recent call last)`、`File "..."`、`During handling of the above exception`、`^^^^`/`~~~` 指示符行（整行只由标记字符组成即算指示符），以及**整行引号包裹的 Cypher 回显行**（如 `"MATCH (n RETURN n"`）——回显无论排在错误之前还是之后都不进原因（由过滤保证，不依赖文案顺序）；
- 超长期望列表折叠为 `expecting {ADD, ALTER, ANALYZE, AS, ATTACH, BEGIN, …}`（保留前 6 个 token）；
- 原因恒为单行且 ≤ 300 字符（截断时用 `…`，并保住行尾 offset 后缀）。

**提示映射**（纯字符串匹配，宽容；图库文案漂移时降级为通用提示，不引入新依赖）。探针句按**后端方言**分支（`backend` 由 `cmd_ladybug` / `cmd_falkordb` 传入，`query()` 边界之外无后端时为 `None`）：

| 命中特征 | 提示内容 |
|---|---|
| `mismatched input '<word>'` 且 `<word>` 是标识符（保留字/别名撞名） | 该词可能是 Cypher/SQL 保留字：换别名（如 `AS order_<word>`）或用反引号包裹（``AS `<word>` ``） |
| `mismatched input '<token>'` 但 token 非标识符（如 `')'`、`'<EOF>'`） | 归到「其它」通用提示（不硬凑保留字建议） |
| `Binder exception: Table <X> does not exist`（标签/边类型不存在） | 按后端给探针句——**Ladybug**（本机实测可用）：`MATCH (n) RETURN DISTINCT label(n) AS label` / `MATCH ()-[r]->() RETURN DISTINCT label(r) AS type`（`type(r)` 在 Ladybug 报 `Catalog exception: function TYPE does not exist`，不能提示）；**FalkorDB**（`falkordb/falkordb:latest` 真机实测）：`MATCH (n) RETURN DISTINCT labels(n) AS label`（返回数组，如 `["PhysicalTable"]`）/ `MATCH ()-[r]->() RETURN DISTINCT type(r) AS type`；`backend=None` 不给 Cypher，只给「先查图中现有节点标签与边类型」+ assets `schema.md` 路径 |
| `Binder exception: Cannot find property <p> for <var>`（属性名不存在） | 属性名可能拼错：查 assets `schema.md` 的属性清单，或 `MATCH (n:<Label>) RETURN * LIMIT 1` 看实际属性名（Ladybug 0.19 实测可用；`backend=None` 时只给 schema.md 措辞，不给 Cypher） |
| 其它（语法/参数错误） | 检查 MATCH/RETURN 子句与括号、引号是否配对；设 `GOVIO_DEBUG=1` 可看完整原始错误 |

后端的两个**事实差异**（FalkorDB 侧为 `falkordb/falkordb:latest` 真机实测）决定上表的实际生效范围：

- FalkorDB 对**不存在的节点标签/边类型不报错，返回空结果**（`MATCH ()-[r:NO_SUCH_EDGE]->() RETURN r` → 退出码 0、0 行）；因此「标签/边类型不存在」提示**只在 Ladybug 侧生效**（Ladybug 报 `Binder exception: Table X does not exist`）。FalkorDB 侧看到空结果不要当成语法错误去改查询。
- FalkorDB 的语法错误位置字段是 **`pos N`**（如 `Invalid input 'RETURN': expected ')', errCtx: CYPHER MATCH (n RETURN n, pos 15`），与 Ladybug 的 `offset N` 不同；原因清洗按原文保留 `pos N`，**不归一成 `offset`**（只有 `offset: N` / `line: N` 参与位置补回）。

`schema.md` 指向运行目录可达的实际路径（默认 `.agents/skills/govio/assets/schema.md`）；运行目录没有该文件时提示仍给默认 assets 路径作参照。

**可诊断性**：完整异常（含 traceback）无论是否 DEBUG 都 `logger.exception` 写入 `~/.govio/logs/query_{YYYYMMDD}.log`；`GOVIO_DEBUG=1` 时额外把原始错误与完整 traceback 回显到 stderr（此时 stderr 不再限于 2 行，退出码仍为 1）。

不做 Cypher 语法校验、自动改写或「猜你想查」（round11 Q3 nonGoals）；合法查询的输出形状与 `.govio/output-*.json` 落盘格式零变化。

### 退出码契约（全局：并发锁）

`main()` 统一拦截并发锁错误（`govio.errors`），所有子命令适用：

| 场景 | 退出码 | 输出 |
|---|---|---|
| `GovioLockError`：图库/配置锁被占用（如 `meta graph` 写入期间的并发读写） | 5（可重试） | `❌ ...`（含持有者 pid/host 与重试指引）→ stderr |
| `GovioLockFatal`：DuckDB 被外部写进程占用等需人工场景 | 6 | `❌ ...`（含处理指引）→ stderr |

退出码 5/6 为编排系统（CI/Airflow）的可编程错误分类；其余失败仍为 1。`query` 子命令同样适用：`query()` 对 `GovioLockError` / `GovioLockFatal` 显式重抛，不被其通用失败兜底（退出码 1）吞掉。

---

## meta/

Knowledge graph maintenance command group: `govio-cli meta`.

原单文件 `cli/meta.py`（1294 行）在 Phase 3 按子命令域拆为包 `src/govio/cli/meta/`，CLI 契约（子命令、参数、退出码、`--help` 文本）零变化。模块职责与依赖方向（parser → commands → steps / graph_ops / common）：

| 模块 | 职责 |
|---|---|
| `parser.py` | `meta()` argparse 装配，唯一入口 |
| `commands.py` | 各 `cmd_*`：参数校验、退出码（失败 1 / 成功含空结果 0）、步骤编排 |
| `steps.py` | 各 `step_*_export`：读源 → 赋 node_id → 幂等写 CSV（同时影子写仓储） |
| `graph_ops.py` | 图后端装载（update/clear）、assets 生成、导入校验报告 |
| `common.py` | 元数据加载器构造（`_build_metadata_loader`）与数据源 schema 解析 |
| `constants.py` | `DEFAULT_ASSETS_DIR` 与 `--source` 相关映射（展示名、schema 提示、URL scheme/默认值） |

`__init__.py` 只 re-export `meta` / `cmd_*` / `step_*_export`（保持 `from govio.cli.meta import meta` 不变）；加载器与 `ConfigManager` / `GraphFactory` / `AssetsGenerator` 等名字留在各自子模块，测试打桩需 patch 所属子模块（如 `govio.cli.meta.common.MysqlLoader`、`govio.cli.meta.graph_ops.ConfigManager`）。

### Subcommands

All subcommands are independent, CLI-only (no config file dependency). All inputs are explicit CLI arguments.

Exception: `import-schema` reads `config.datasources` to resolve the connection target (DuckDB file path, or connection URL with in-process password backfill) from a datasource name.

| Subcommand | Description |
|---|---|
| `meta meta` | Import TDS/DuckDB/MySQL/PostgreSQL/Trino metadata (Datasource, PhysicalTable, Col, HAS_COLUMN, OWNS) |
| `meta std` | Import data standards (Standard nodes, TDS only) |
| `meta compliance` | Export existing standard-column associations (COMPLIES_WITH, TDS only; `--datasources-file` 必填) |
| `meta rel` | Import table relationships (RELATES_TO edges) |
| `meta metric` | Import metric/dimension definitions (Metric, Dimension + 5 edge types) |
| `meta graph` | Graph database management (update/rebuild/clear + assets) |
| `meta recommend` | Data standard recommendation (schema scope from `--datasource`); produces draft `recommendations_<schema>.csv` for human review, not final edges |
| `meta schema` | Print input JSON Schema (metric / relationship / datasource) |
| `meta import-schema` | Import metadata from a configured datasource (duckdb / mysql / postgres / trino) to graph (shortcut for meta + graph) |

Recommended order: `meta` → `std` → `compliance` → `rel` → `metric` → `graph`

### Data Sources

`meta meta` 覆盖单一信息来源（`--source`）；各来源分多次运行，通过仓储合流（`MetadataRepository.apply(ChangeSet)`，CSV 为导出格式）：

- **tds**: 从元数据库读取；`--kundb`、`--workspace-uuid`、`--datasources-file` 必填
  - 抽取范围 = 声明文件各条目 `filter.schemas` 的并集（**不接受 `--schemas`**）
  - 一次运行可产出多个 `Datasource` 节点（声明文件全部条目）及其 `OWNS` 归属
- **duckdb / mysql / postgres / trino**: 从一个实际数据源读取；`--db`、`--schemas`、`--datasource` 必填
  - 过滤由 CLI `--schemas` 执行；一次运行对应一个 `Datasource`
  - 提供 `--datasources-file` 时按声明校验/合并定义，否则按 CLI 参数自动声明（`source_type` 取 `--source`，`filter.schemas` 取 `--schemas`）

`--db` 语义随 `--source` 变化：

| `--source` | `--db` 格式 | 示例 |
|---|---|---|
| `duckdb` | DuckDB 文件路径 | `./data/local.duckdb` |
| `mysql` | 连接 URL（scheme: `mysql` / `mysql+pymysql`） | `mysql://user:pass@host:3306/db` |
| `postgres` | 连接 URL（scheme: `postgres` / `postgresql` / `postgres+psycopg` / `postgresql+psycopg`） | `postgresql://user:pass@host:5432/db` |
| `trino` | 连接 URL（scheme: `trino` / `trino+http` / `trino+https`） | `trino://user:pass@host:8080/catalog` |

- URL 省略 user / port 时取各加载器默认值（mysql: `root`/3306，postgres: `postgres`/5432，trino: `trino`/8080）
- trino URL 路径必须恰好为 catalog 一段，schema 由 `--schemas` 指定（路径带第二段或缺 catalog 报错）
- trino URL 含密码时构造 `trino.auth.BasicAuthentication`（此时必须同时给 user）；`trino+https` 表示 HTTPS 连接
- URL scheme 与 `--source` 不匹配、URL 非法或缺 host 时，`step_meta_export` 打印 `❌ ...` 并返回 None（`cmd_meta` 退出码 1）

DuckDB 文件通常只有单个用户 schema `main`；缺省 `--schemas` 会静默导出 0 张表，因此必须显式指定。

### Empty-Result Guard

`step_meta_export` aborts before writing any CSV when no table is found (`df_tables.empty`):

```python
_describe_duckdb_schemas(db_path) -> str   # read-only "main(5 张表)、..." hint for the error message
```

- Returns `None`, `cmd_meta` exits with code 1
- Error text: `❌ 未发现任何表: schema [...] 在元数据源中不存在或为空（未写入任何 CSV）`
- For `duckdb`, the message appends the importable schemas of the file via `DuckDBLoader.list_schemas()`, so callers never need to connect to the source database themselves；消息里的目标标识用脱敏展示名 `db_display`，不拼连接串 `db_path`
- Renaming a schema during import is not supported; `full_table_name` 恒为 `<datasource_name>.<schema>.<table>`

### Schema Discovery on Missing `--schemas`

When `--schemas` is omitted in 非 TDS 模式, `cmd_meta` prints an error message **plus** source-dependent hints:

| Source | Hint |
|---|---|
| any non-tds | 错误行含来源相关 schema 语义（`duckdb`: `DuckDB 文件默认 schema 为 main`；`mysql`: `MySQL 中 schema 即库名`；`postgres`: `PostgreSQL 常用 schema 为 public`；`trino`: `Trino schema 为 catalog 下的命名空间`） |
| `duckdb` with `--db` | 额外列出可导入 schema（`DuckDBLoader.list_schemas()`，如 `📖 test.duckdb 中可导入的 schema: main(5 张表)`） |
| `mysql` / `postgres` / `trino` | 无额外提示（无法离线列举 schema，按错误行的 schema 语义重试） |
| `tds` | 不接受 `--schemas`（抽取范围由 `--datasources-file` 的 `filter.schemas` 决定） |

`--db` / `--datasource` 缺省时先于 `--schemas` 报错（`❌ {Source} 模式需要指定 --db（文件路径/连接 URL）` / `❌ {Source} 模式需要指定 --datasource`）。

### `rel` Subcommand（表引用、退出码、0 关系不动 CSV）

```bash
# 推荐：带数据源作用域，两段式引用（schema.table / 裸 table）确定性解析
govio-cli meta rel --file ./ref/relationships.json --output ./data/meta --datasource chocolate

# 不带 --datasource：Q1 口径（全局唯一后缀补全，多候选报错）
govio-cli meta rel --file ./ref/relationships.json --output ./data/meta
```

| Argument | Required | Default | Description |
|---|---|---|---|
| `--file` | Yes | — | 表关系 JSON 文件路径（schema 见 `meta schema relationship`） |
| `--output` | No | `./output` | CSV 目录（需已由 `meta meta` 写出 `PhysicalTable.csv` / `Col.csv`） |
| `--datasource` | No | 无（全局解析） | 指定数据源作用域，使 `schema.table` / 裸 `table` 可**确定性**解析（值必须存在于本目录 `Datasource.csv` 的 `datasource_name`） |

**前置条件**：`--output` 必须指向**已含** `PhysicalTable.csv` 与 `Col.csv` 的既有 CSV 目录（先跑 `meta meta`）。

**表引用**：`source` / `target` 的 `PhysicalTable` 应为全限定名 `<datasource>.<schema>.<table>`（与 `PhysicalTable.full_table_name` 一致）。为兼容手工写的缺前缀文件，loader 会先按 `full_table_name.endswith("." + 表引用)` 做**唯一后缀匹配**：`schema.table`（缺目录段）与裸 `table`（缺两段）在唯一命中时补全为全限定名，逐条映射只走 `logger.info`（裸表名命中升 `warning`），成功时另给一条「建议直接改写文件」汇总告警并**附最多 3 条映射示例**（`如 schema.table → <datasource>.schema.table、…`；`meta` 命令未配 logging，`info` 在终端不输出，示例以告警形式可见）；**补全只在内存，不改写用户 JSON 文件**。0 命中或多候选一律不猜：逐条报出输入名、候选 `full_table_name`（单个 context 最多 10 个，超出以 `…` 收尾）与「表引用必须是 `<datasource>.<schema>.<table>`」指引后失败退出。schema 侧仍严格（`relationship_schema.json` 的 `pattern` 要求全限定名，`govio-cli meta schema relationship` 输出即此口径）；两侧分工见 [metadata.md](metadata.md#relationship-schema-relationship_schemajson)。

**解析顺序（`--datasource X` 时：确定性，不是猜测）**——与不带时的全局后缀匹配互斥：

| 步骤 | 条件 | 结果 |
|---|---|---|
| a | 引用精确命中某条 `full_table_name` | 其第一段（数据源）必须等于 `X`：一致则直接用；**不一致报错**「表 X 属于数据源 A，与 --datasource B 不一致」（跨源矛盾不静默） |
| b | 未精确命中，但 `<X>.<引用>` 精确命中 | 用该行（`schema.table` 与裸 `table` 都靠这一步确定性解析；映射记 `logger.info`） |
| c | 仍不命中 | 只在数据源 `X` 的作用域内做后缀唯一匹配：唯一则用；0 或多候选报错（候选只列 `X` 内的表，附全限定名指引） |

因此两段式在同一份 CSV 里有多个同名 `schema.table`（不同数据源）时：不带 `--datasource` 是多候选报错，带 `--datasource` 则是唯一确定结果。补全后的汇总告警文案与 Q1 一致（不新增文案；作用域下出现频次自然更低）。`--datasource X` 不是 `X` 下的表仍报错，不做「跨作用域猜测」。

| 情形 | 退出码 | 输出 |
|---|---|---|
| 成功导出 ≥1 条 `RELATES_TO` 边 | 0 | stdout `✓ RELATES_TO 已导出: N 个关系 来自[<file>]`（带 `--datasource` 时逐字节相同） |
| 任一表引用无法解析（0 命中 / 多候选），即使其它关系有效 | 1 | stderr `❌ 关系文件校验失败（存在无法解析的表引用，或没有有效关系），未导出 RELATES_TO.csv` + 逐条原因（含输入名、候选 `full_table_name`、全限定名指引） |
| `--datasource X` 与全限定引用矛盾（表属 A ≠ X） | 1 | 同上 ❌ 句 + 原因行 `表 '<full_table_name>' 属于数据源 'A'，与 --datasource 'X' 不一致；…或把 --datasource 改为 'A'` |
| `--datasource X` 作用域内 0 候选 | 1 | 同上 ❌ 句 + 原因行 `表 '<引用>' 在数据源 'X' 内不存在（无候选）；表引用必须是 <datasource>.<schema>.<table>…` |
| `--datasource X` 作用域内多候选 | 1 | 同上 ❌ 句 + 原因行 `表 '<引用>' 在数据源 'X' 内有 N 个候选（…），请写全限定名避免歧义`（候选只列 X 内的表） |
| `--datasource X` 不存在于本目录 `Datasource.csv` | 1 | stderr `❌ 数据源 'X' 不存在（可用: a、b）`（无 CSV 时同位置报 `无法校验 --datasource 'X'`） |
| 0 条有效关系（表引用/列全部不匹配） | 1 | stderr 同一句中性的 ❌ 语句 + 最多 5 条原因（`MAX_REPORTED_REASONS`，超出打 `…共 N 条`）；具体成因看原因行（如 `关系 0 source: 列 'x' 不存在于 Col 数据中`） |
| 缺 `PhysicalTable.csv` / `Col.csv` | 1 | stderr `❌ 需要先导入元数据（PhysicalTable.csv, Col.csv），请先运行 meta meta` |
| 关系文件无法加载（不存在 / JSON 非法 / schema 校验失败） | 1 | stderr `❌ 无法加载关系文件: <原因>` |
| 边引用完整性违规（`IngestViolationError`） | 1 | stderr `❌ <原因>` |

**0 有效关系时不动既有 CSV**（owner 2026-12-26 口径）：失败路径不调用 `repo.apply` / `repo.export_csv`——`RELATES_TO.csv` 不存在则不创建，已存在则逐字节不变。修复前行为是「0 关系仍落仅含表头的空表」（仓储快照删 + export），等于静默抹除既有边，并以 `✓ 已导出: 0 个关系` 退 0 的假成功收场。同一不变式适用于任一表引用无法解析的情形（同样不动 CSV）。

### Step Functions

Each subcommand maps to an independent, idempotent step function:

```python
step_meta_export(output, source, db_path, db_display, schemas, datasource_name, datasource_file, kundb, workspace_uuid) -> tuple[df_tables, df_columns] | None
step_std_export(output, kundb, workspace_uuid) -> None
step_compliance_export(output, kundb, workspace_uuid) -> None
step_rel_export(output, relationship_file, repo=None, datasource=None) -> bool
step_metric_export(output, metric_file) -> bool
```

`step_metric_export` 的五类指标边 ID 重映射委托 `metadata.metric._remap_metric_edges`；非空边、固定顺序、DataFrame 与异常契约不变，老路径 `export.make_csv` 共用该实现。

`step_meta_export` 的 `db_path`（`str | URL`）随链路变化：`meta meta` 链传用户 `--db` 字符串（duckdb 为文件路径，mysql / postgres / trino 为连接 URL，形态逐字节不变）；`meta import-schema` 链传 `crypto.resolve_credential` 回填后的 `sqlalchemy.URL` 对象（明文密码随 URL 对象、str/repr 自动打码，不进 URL 字符串；口径与 docs/specs/metadata.md「URL scheme 归一与 source 分发」一致）。`db_path` 是**连接目标**（mysql 等含明文密码），只进加载器，不进任何用户可见消息；`db_display` 是**脱敏展示名**（不含密码），是消息里唯一允许出现的目标标识（凭据纪律，PR #32 评审风险 1 的处置）。

加载器构造由 `_build_metadata_loader` 完成（`src/govio/cli/meta/common.py`）：

```python
_build_metadata_loader(source, db, schemas, datasource_name) -> MetadataLoader
# duckdb -> DuckDBLoader；mysql -> MysqlLoader；postgres -> PostgresLoader；trino -> TrinoLoader
# URL scheme 与 --source 不匹配、URL 非法或缺 host 时抛 ValueError
```

### Metadata Repository（ChangeSet 增量）

增量分类由元数据仓储承载（`src/govio/metadata/repository.py`，SQLite 载体 `~/.govio/meta.sqlite3`，路径可注入）：

```python
diff(frames) -> ChangeSet          # 与仓储现状按业务键分类（added/updated/skipped/deleted）
apply(changeset) -> None          # 应用 ChangeSet（可 record_changes 计数）
export_csv(output) -> list[Path]  # 导出 CSV（loader 消费的文件来源；列序按元模型规范化）
take_changes() -> dict            # 取用并清零分类计数，供下文「校验报告」的 changes 使用
# take_changes(entities) / peek_changes(entities)：只取/只清零指定实体的增量
# （`meta graph --only` 不订阅未选中实体，其余实体的增量留给下一次完整报告）
```

分类口径（新增/更新/跳过/删除）见下文 `changes` 口径；原 `merge.py` 与 `import-delta.json` 机制已随 round8 A4 仓储化退役。

### `schema` Subcommand

`govio-cli meta schema {metric|relationship|datasource}` — 输出标准 JSON Schema（UTF-8），供外部 agent 生成可被 `meta metric` / `meta rel` / `meta meta` 导入的标准数据。

```bash
govio-cli meta schema metric
govio-cli meta schema relationship -o relationship_schema.json
govio-cli meta schema datasource
```

| Argument | Required | Default | Description |
|---|---|---|---|
| `schema_name` (positional) | Yes | — | `metric` / `relationship` / `datasource` |
| `-o/--output` | No | stdout | 输出文件路径 |

输出内容与包内 schema 文件一一对应：`src/govio/metadata/metric_schema.json`、`relationship_schema.json`、`datasource_schema.json`。

### `recommend` Subcommand

`meta recommend` 用 `--datasource NAME` 替代原 `--app-map`：schema 分析范围从该 `Datasource` 的 `filter.schemas` 解析，解析顺序为 `--datasources-file` → `--csv-dir/Datasource.csv`。

**行为变更（breaking，随 0.9.0）**：`meta recommend` 不再直写定稿边 `COMPLIES_WITH.csv`，改为每 schema 产出**推荐初稿** `recommendations_<schema>.csv`（前两列 `:START_ID(Col)` / `:END_ID(Standard)` 与 COMPLIES_WITH 同构 + 审阅辅助列，格式见 `metadata.md` recommend_entry 节）。成功后 stdout 打印初稿位置与定稿指引；定稿链路 = 人工审阅初稿 → 保留确认行前两列另存 `COMPLIES_WITH.csv` 落 `meta graph` 的 `--output` → 既有导入链路（零新命令，`meta review`/candidates 在 backlog）。`--apply-directly` 逃生阀从未引入（拍板不保留）。CLI 旗标与退出码契约不变。

### Graph Management

```python
_update_graph(output, graph_mode, *, lock_wait=None, lock_fail_fast=False, only=None,
              report_state=None) -> bool
_clear_graph(*, lock_wait=None, lock_fail_fast=False) -> bool  # Clear graph database
_generate_assets(assets_dir) -> None                    # schema.md, names, metrics_index.md
_write_import_report(output, graph_mode, report_arg, *, only=None, graph_state=None) -> None
```

`meta graph` accepts `--assets-dir <path>` (default `.agents/skills/govio/assets`). The path is resolved to an absolute path and passed to all three helpers. `_generate_assets()` prints the absolute path on success.

Graph backend config is read from `~/.govio/config.yaml` (`graph` section). Supports two backends:
- FalkorDB: upsert/import/delete
- Ladybug: upsert/import/delete（copy-on-write 代际 + CURRENT 指针）

`meta graph` 在图数据更新失败时打印 `❌ graph 更新失败（未生成校验报告）` 并退出码 1（不再误报 ✅）。

`meta graph` 参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--output` | `./output` | CSV 目录（需已由 `meta meta` / `meta rel` / `meta metric` 产出） |
| `--assets-dir` | `.agents/skills/govio/assets` | assets 输出目录（`--only` 时不重生成） |
| `--mode` | `update` | `update`（增量 upsert）/ `rebuild`（全量重建）/ `clear`（清空） |
| `--report` | `<output>/import-report.json` | 校验报告输出路径 |
| `--only` | 无（全量） | 只刷所选实体（逗号分隔，可重复累加）；仅与 `--mode update` 搭配，详见下文 |

### `--only`（部分实体增量刷写）

`meta graph --only <Entity[,Entity]>` 只把所选实体的 CSV 交给图 loader（可重复旗标累加，如
`--only RELATES_TO --only HAS_COLUMN`）。取值限定 graphmodel 的实体标签全集（节点：`Datasource` /
`PhysicalTable` / `Col` / `Standard` / `Metric` / `Dimension`；边：`HAS_COLUMN` / `OWNS` /
`COMPLIES_WITH` / `RELATES_TO` / `USES_TABLE` / `REFERS_COLUMN` / `DERIVED_FROM` /
`DIMENSION_USED` / `SUPERSEDES`）。

| 规则 | 行为 |
|---|---|
| 模式 | 仅与 `--mode update` 搭配；与 `--mode rebuild` / `--mode clear` **互斥**（全量语义），互斥报错 → stderr + 退出码 1 |
| 未知实体 | `❌ 未知实体: <名>；可用实体: <全集>` → stderr + 退出码 1 |
| 端点完整性 | 导入边前先校验所选边 CSV 的端点 `node_id` 在**现图**存在（按端点标签分批 `WHERE n.id IN $ids`，批 ≤500；FalkorDB 按属性 `` `:ID(<Label>)` `` 两态探测，`id(n)` 是数字内部 id、不与 node_id 比）；图不可查（`backend: none`）时回退 `--output` 目录对应节点 CSV 的 ID 集合；缺失 → `❌ --only 端点校验失败：N 个端点 node_id 在现图/CSV 目录中不存在（示例: ≤5 条）；图未做任何改动` → stderr + 退出码 1，**校验早于代际复制/upsert，图零改动** |
| 端点门：无法可靠校验 | 探测不可靠（FalkorDB 属性 `` `:ID(<Label>)` `` 拿不到可靠的非空字符串结果、`id(n)` 返回**数字内部 id**，或图不可查）→ 走**另一条**消息 `❌ --only 端点校验失败：无法在现图中可靠校验端点 node_id（FalkorDB 节点 ID 口径不匹配或图不可查），图未做任何改动`（+ 提示先不带 `--only` 跑一次全量重建、检查 FalkorDB 版本是否把 `:ID(<Label>)` 落为节点属性）→ stderr + 退出码 1；**不把「校验不了」报成「端点全缺失」** |
| 端点须已在现图 | 即使本轮**同时**选中某节点标签与其边（如 `--only PhysicalTable,RELATES_TO`），端点仍须**已在现图**：门只看现图，不因本轮将写入而放行（owner R4 的严格侧口径） |
| 依赖闭包 | **不自动展开**依赖节点（owner 2026-12-26 裁决）：缺端点就硬报错，提示先不带 `--only` 跑全量 |
| assets | **不重新生成** assets（部分刷写时 assets 反映全量会误导），stdout 打印提示引导需要时跑完整 `meta graph` |
| 校验报告 | 照常写 `import-report.json`：`applied` 只含所选实体，`graph_state` 仍给全量实测计数供对账，`changes` 只订阅所选实体（未选中实体的会话增量保留给下一次完整报告） |

未选中实体的图数据不受影响（Ladybug 增量是 copy-on-write 基底上的 upsert，未写入的表/边原样保留）。
不带 `--only` 时上述语义全部退回既有全量行为。

并发锁参数（`meta graph` / `meta import-schema` 均支持）：

| 参数 | 说明 |
|---|---|
| `--wait SECONDS` | 图库写锁等待秒数（默认 30，指数退避 + jitter；超时退出码 5） |
| `--fail-fast` | 锁被占用时立即失败而不等待（CI 推荐） |

Ladybug 写入采用 copy-on-write：新代文件（`<db>.gen<N>`）上写入，成功后原子
切换 `<db>.CURRENT` 指针（详见 [graph.md](graph.md#ladybug-generationcopy-on-write-代际指针)），
读者任意时刻见完整旧版或完整新版；写锁文件为 `<db>.lock`。

CSV 兼容性（0.8.1 缺陷修复）：

- `meta rel` 写盘前规范化 `RELATES_TO.csv` 表头（端点列置首、元数据列随后、剔除全空/未知列，
  如历史杂散列 `source,target`）；0 条有效关系时**不写盘**（0.8.1 时代是「只写规范表头」，
  round11 Q1 起改为不动既有 CSV + 退出码 1，见上文 `rel` Subcommand）
- `meta graph` 对表头不规范的边 CSV 先容错处理（端点列重排/杂散列丢弃并告警），
  端点列缺失时报可读错误；`--mode update` 对旧版表结构的图库缺属性列时跳过写入并告警，
  指引用 `--mode rebuild` 全量重建（不再透出 Ladybug Binder / `Cannot find property` 裸异常，
  详见 [graph.md](graph.md) Ladybug Loader）

### 校验报告（import-report.json）

`meta graph` / `meta import-schema` 在图库更新成功后产出机器可读的校验报告：

| Argument | Required | Default | Description |
|---|---|---|---|
| `--report` | No | `<output>/import-report.json` | 报告输出路径 |

报告字段（`report_version` = 2）：

| 字段 | 内容 |
|---|---|
| `import_counts` | CSV 目录现状：各节点/边类型行数（`nodes` / `edges`）；与本次写不写图无关，`--only` 时仍为全量 |
| `applied` | **本次真正交给图 loader 的行数**（`nodes` / `edges` 按实体名 + `totals` + `mode`）；`--only` 时只含所选实体；`backend: none` 时为 `null` |
| `applied_reason` | `applied` 为 `null` 的原因（如「未配置 graph backend（backend=none），本次未向图写入」）；正常时为 `null` |
| `graph_state` | **写图后对图后端实测的类型计数**：`nodes` / `edges`（按 graphmodel 声明实体，图中不存在的类型计 0）、`available`、`reason`、`queried_at`；不可查（库文件缺失/连接失败/语法差异/`backend: none`）时 `available=false` + `nodes`/`edges` 为 `null` + `reason` 字符串，**不抛异常、不改退出码、不影响报告落盘**。`queried_at` 在 `backend: none` / 未发起查询时为 `null`，只有查询失败（`_error_state`）才填时间 |
| `changes` | **仓储视角的本会话增量**（新增/更新/跳过/删除，`nodes` / `edges` 按类型 + `totals`） |
| `checks` | 三项校验：`duplicate_node_ids` / `missing_required` / `orphan_edges`，每项含 `status`/`count`/`examples`（样例最多 5 条） |
| `summary` | `status`（pass/fail）与计数汇总：`checks_total` / `checks_failed` / `changes_totals` / `applied_totals`（与 `changes_totals` 并列） |
| 其它 | `report_version`（=2）/ `generated_at` / `csv_dir` / `mode` / `backend` |

**三段计数口径必须分开读（round11 Q2）**：`import_counts` 是 CSV 目录行数，`applied` 是本次交给
loader 的行数，`graph_state` 是图里实测的对象数，三者本来就可能不等（如 `--only` 或共享 CSV 目录）。
典型误读已封堵：`changes.skipped = 3` **不等于「没写入图」——**幂等重跑时边已存在所以分类为 skipped，
但本轮仍把 3 行交给 loader（`applied.edges.RELATES_TO = 3`）且图里确有 3 条边
（`graph_state.edges.RELATES_TO = 3`）。对账请以 `applied` + `graph_state` 为准，`changes`
只说明仓储业务键的变化。

`applied` 的取数源是**本轮交给 loader 的那个 `--output` 目录**（不是持久化仓储快照：仓储全局持久且
`adopt_csv_dir` 不清理，共享仓储/多目录时快照会虚报——dirA 全量后再用只放几条边的 dirB 跑
`meta graph`，`applied.nodes` 不得再报 dirA 的实体；`import_counts` / `checks` 仍是仓储快照的既有语义）。

- `changes` 口径与图后端无关：按业务键分类（新增=键不存在 / 更新=键存在但值变化 / 跳过=键存在且值相同，值按字符串比较、NaN 视为空串），由仓储 `ChangeSet` 承载，`take_changes()` 取用并清零；`deleted` 仅源侧事实（表/列/标准随快照消失）计数，治理决策（贯标/关系/指标）永不自动删，图中幽灵留 `--mode rebuild` 清理
- `--only` 时 `changes` 只订阅所选实体（`peek_changes(entities)` / `take_changes(entities)`）：未选中实体的会话增量不被取走，留给下一次完整报告；`--only` 不走 `diff`/`apply`，不会把未选中实体算进本轮 `changes`
- 旧字段（`import_counts` / `changes` / `checks` / `summary.status`）在 `report_version=2` 下全部保留，旧消费方按名取值不受影响，无需改读法（新增字段仅为追加）
- 摄取波次与引用完整性为仓储内核强制校验（round8 A5）：违规抛可读错误（`摄取波次违规: …`（缺哪个前置 Wave 的什么实体）/ `引用完整性违规: …`，stderr + 退出码 1）；Wave 1 原子批次部分失败不落半态
- 图更新失败时**不写报告**（不留半截），`meta graph` / `meta import-schema` 退出码 1
- stdout 保留原有 ✓/行数体验，追加 `✓ 校验报告已写入: <path>（校验结果: pass/fail）`
- 重复导入幂等（同批输入两轮导入后图库状态一致、第二轮 changes 全为 skipped）由 `tests/test_meta_idempotent.py` 固化；报告/校验的单元测试见 `tests/test_import_report.py`（含 `applied` / `graph_state` 三态：真实 ladybug 有计数 / `backend: none` 为 null / 查询失败置 reason 不抛）；`--only` 用例见 `tests/test_meta_graph_only.py`

### `import-schema` Subcommand

Shortcut that combines `meta meta` + `meta graph` for datasources already configured via `govio-cli onboard`. Reads the datasource entry from `~/.govio/config.yaml`, dispatches the `--source` type by URL scheme (normalized: strip `+driver` suffix, lowercase — shared single-point module `govio.dburl`), backfills the connection password in-process for masked URLs, then runs the full pipeline: CSV export → graph update → assets generation.

```bash
govio-cli meta import-schema --datasource mydb --schemas main,analytics
govio-cli meta import-schema --datasource mydb --schemas main --output ./data --assets-dir ./assets --mode rebuild
```

| Argument | Required | Default | Description |
|---|---|---|---|
| `--datasource` | Yes | — | Datasource name from `config.datasources` (duckdb / mysql / postgres / trino) |
| `--schemas` | Yes | — | Comma-separated schema list |
| `--output` | No | `./output` | CSV intermediate directory |
| `--assets-dir` | No | `.agents/skills/govio/assets` | Assets output directory |
| `--mode` | No | `update` | `update` / `rebuild` / `clear` |
| `--report` | No | `<output>/import-report.json` | 校验报告输出路径（见「校验报告」） |

Supported URL schemes (after normalization) and dispatched `--source` types:

| Normalized scheme | `--source` | Notes |
|---|---|---|
| `duckdb` (incl. `duckdb+...`) | `duckdb` | URL is the file path (`duckdb://<path>`); bare path without `://` (e.g. `./data/local.duckdb`) is also treated as a DuckDB file path |
| `mysql` (incl. `mysql+pymysql`) | `mysql` | password backfill |
| `postgres` / `postgresql` (incl. `+psycopg`) | `postgres` | password backfill |
| `trino` (incl. `trino+http` / `trino+https`) | `trino` | password backfill; URL path is the catalog, schemas come from `--schemas` |

After dispatch the raw URL scheme (with `+driver` suffix) is pre-checked against the loader whitelist (`cli/meta/constants.py` `SOURCE_URL_SCHEMES`): normalization accepts any `+driver`, but loaders only support the whitelisted forms (e.g. `mysql` = `mysql` / `mysql+pymysql`). A non-whitelisted form (e.g. `mysql+mysqldb://`, `postgresql+psycopg2://`) fails with a readable message listing the supported forms and the two-step fallback.

Credential handling (凭据纪律): the masked URL + `encrypted_password` (Fernet) in config are decrypted and recombined via `govio.crypto.resolve_credential` into a SQLAlchemy `URL` object **in process memory only** (str/repr auto-mask the password and percent-encoding is handled by SQLAlchemy, so the plaintext password never enters a URL string). The plaintext password never appears in argv / stdout / stderr / logs / progress output / exception traces; every URL printed in errors is the masked display name (`***`, same convention as `parse_password_from_url`); no debug output prints the backfilled URL. `govio.crypto.mask_password` masks the literal password in raw / `urllib.parse.quote` / `unquote` forms and rewrites any `scheme://user:<password>@` userinfo segment (PR #32 评审风险 2 处置). Read errors carry only the exception type name + a classified reason (connection failure vs internal defect) — never the raw exception message, which may embed an unmasked URL (PR #32 评审风险 1/5 处置).

Error branches (all: one-line `❌` message on stderr, exit code 1, no stack trace):

| Case | Message guidance |
|---|---|
| Datasource name not found | lists configured datasource names, hints `onboard --add-datasource` |
| URL missing / empty | points at `config.datasources.<name>.url` |
| Masked URL without `encrypted_password` | hints `onboard --add-datasource --overwrite` |
| Decrypt failure (key mismatch / corrupt ciphertext) | hints re-configuring credentials; never echoes ciphertext or password |
| Unsupported scheme | lists configured type vs supported types (duckdb / mysql / postgres / trino), hints the two-step `meta meta` + `meta graph` fallback |
| URL scheme outside the loader whitelist (e.g. `mysql+mysqldb://`) | lists the supported forms for the dispatched type + the two-step fallback |
| Connection failure (driver / network errors) | masked display URL + exception type name, hints checking network / credentials |
| Internal defect (non-driver errors) | labeled as internal error (not connection failure), keeps the exception type name only |

同时生成 `Datasource.csv` / `OWNS.csv`：`datasource_name` 取 `--datasource`，`source_type` 取 scheme 分发的 source 类型（duckdb / mysql / postgres / trino），`filter.schemas` 取 `--schemas`。

---

## sql.py

Metric SQL assembly: `govio-cli sql build`. Caliber conflict check: `govio-cli sql caliber`.

### Subcommands

| Subcommand | Arguments | Description |
|---|---|---|
| `build` | `-f/--file JSON_FILE`, `-o/--output SQL_FILE` | Assemble metric SQL from JSON spec |
| `caliber` | `--sql SQL_TEXT` \| `--sql-file SQL_FILE`, `-m/--metric REF` (repeatable) | Compare SQL against graph metric definitions (caliber conflict check) |

### Usage

```bash
# Print to stdout
govio-cli sql build -f query.json

# Output to file
govio-cli sql build -f query.json -o output.sql

# From stdin
cat query.json | govio-cli sql build
```

### `caliber` Subcommand

口径冲突检测：SQL 与图谱指标定义（formula/business_definition/statistical_scope/time_scope/REFERS_COLUMN，
并沿 `DIMENSION_USED` 读取 `Dimension` 的 `values_example` 维度声明）比对，输出机器可读 JSON。
指标可按 `code` 或节点 ID 指定（`--metric` 可重复）。参数与 JSON 形状未变；比对深度见
`docs/specs/metadata.md` 的 caliber.py 一节。

```bash
govio-cli sql caliber --sql "SELECT SUM(amount) FROM orders" --metric m_sales_amount
govio-cli sql caliber --sql-file query.sql --metric m_sales_amount --metric m_order_count
```

Output（stdout 单行 JSON，ensure_ascii 转义）：

```json
{"results": [{"metric": {"id": "ME...", "code": "m_sales_amount", "name": "销售额"}, "status": "consistent", "differences": []}]}
```

- `status`：`consistent`（一致）| `conflict`（确定冲突）| `unknown`（无法判定）。
  判定纪律：**宁可 unknown 不误报 conflict**。
- `differences[]`：`{aspect, expected, found, detail?}`，aspect 取
  `aggregation`（聚合口径）| `filter`（过滤/统计范围与维度限定条件）| `time_scope`（时间窗与时间粒度）|
  `column`（引用列）| `metric`（指标未找到）| `sql`（SQL 无法解析）。
- 退出码：比对完成（含 conflict/unknown 结果）退出 0；坏输入（缺 SQL / 缺
  `--metric` / 文件不存在）、配置或图后端错误退出 1（错误只落 stderr）。
  图谱中查不到的指标按单指标 `status: "unknown"` 降级，不视为命令失败。

---

## std_recommend.py

```python
std_recommend(output_dir, kundb, workspace_uuid, datasource_name, schemas, csv_dir) -> None
```

All parameters are explicit function arguments. `schemas` 由 `meta recommend` 从 `Datasource.filter.schemas` 解析后传入，调用 `data_standard_recommend()`（`csv_dir` 仅用于目录校验/参数回显，不再下传）。Called by `meta recommend` CLI subcommand.

成功分支打印初稿位置（逐 schema 的 `recommendations_<schema>.csv`）与定稿指引（人审 → `COMPLIES_WITH.csv` → `meta graph`）；不再打印「✓ 关系文件已生成」（即使目录有陈旧 `COMPLIES_WITH.csv` 也不误报）。失败分支（`❌ 推荐失败: ...` → stderr + exit 1）不变。

---

## observe.py

Data table observation subcommand dispatcher: `govio-cli observe`.

### Subcommands

| Command | Arguments | Description |
|---|---|---|
| `info` | `--datasource`, `--df`, `--name NAME [--rows N]` | Query datasource/DataFrame info |
| `load` | `--name`, `(--datasource\|--memory)`, `--sql`, `-o OUTPUT` | Load DataFrame from DB or memory |
| `release` | `--name NAME` or `--all` | Release (delete) DataFrames |
| `compare` | `--source`, `--target`, `--join-columns COLS` | Compare two DataFrames |
| `explore` | `--dataframes` (optional) | Explore relationships |
| `profile` | `--dataframes` (optional), `--max-group-ratio F` (optional) | Profile DataFrame evidence (uniqueness/FD/nulls/fanout, `observe-data.md` 为准) |
| `visualize-relations` | `--relations-file FILE` | Generate visualization |
| `chart` | `--name`, `--type bar\|line`, `--x`, `--y`, `-o OUTPUT` | Generate PNG chart |

### `info` Subcommand

Merges previous `show-datasource`, `list`, and `show` into one unified command:
- No flags: returns overview (datasource names + DataFrame list)
- `--datasource`: list configured datasource names
- `--df`: list loaded DataFrames
- `--name NAME [--rows N]`: show DataFrame structure and sample data (read-only)

### `load --memory` Mode

Loads all registered DataFrames into an in-memory DuckDB, executes SQL against them, and stores result back. Enables DataFrame-to-DataFrame transformations without database access. The store may be empty: self-contained SQL (`read_csv(...)` / `parquet_scan(...)` / constant `SELECT`) executes without any loaded DataFrame (`source_tables: []`); SQL referencing a table that is not loaded/released fails with `引用的 DataFrame 'x' 未加载或已释放` (exit 1, issue #36).

```bash
# Load from DB
govio-cli observe load --name orders --datasource prod_db --sql "SELECT ..."

# Transform in memory
govio-cli observe load --name summary --memory --sql "SELECT customer_id, SUM(amount) FROM orders GROUP BY customer_id"
```

### `chart` Subcommand

Generates PNG charts from loaded DataFrames:

```bash
govio-cli observe chart --name sales --type bar --x region --y revenue -o /tmp/sales.png
govio-cli observe chart --name monthly --type line --x month --y revenue -o /tmp/trend.png
```

Supports `bar` and `line` chart types. Includes Chinese font fallback chain.

### `load -o` Output

When `-o/--output` is specified, writes DataFrame content as JSON (records orientation, UTF-8, indented) to the specified file path.

`observe()` 的 load 分发直接使用 argparse 已解析的 `args.output`（未指定时仍为 `None`）；`-o` 的文件格式、返回字段与退出码契约不变。

### 退出码契约（observe 全部子命令）

| 场景 | 退出码 | 输出 |
|---|---|---|
| 成功（含空结果/无匹配/无差异：0 行 DataFrame、空关系列表、`released: []`、空概览） | 0 | stdout 结果 JSON（`success: true` 或列表/概览 JSON） |
| load：SQL 错误 / 连接失败 / 内存加载失败（引用未加载/已释放的 DataFrame；自包含 SQL 空 store 可成功） | 1 | stdout 保留结果 JSON（`success: false, error: ...`，契约向后兼容）+ `❌ {error}` → stderr |
| compare / explore / chart / show（info --name）：DataFrame 不存在 | 1 | stdout 保留 `{"success": false, "error": ...}`（字段契约不变）+ `❌ {error}` → stderr |
| compare：比对执行错误（如 join 列不存在）；explore：探查执行错误 | 1 | stdout `{"success": false, "error": "比对执行错误: ..."}` + `❌ ...` → stderr |
| chart：列不存在 / 图表类型非法（render_chart 返回 success:false）/ 渲染异常 | 1 | stdout 保留 `{"success": false, "error": ...}` + `❌ {error}` → stderr |
| show：`--rows` 为负数（参数非法） | 1 | `❌ 样本行数不能为负数: ...` → stderr |
| release：`--name` 指定的 DataFrame 不存在 | 1 | stdout 保留 `{"success": false, "error": ...}` + `❌ {error}` → stderr |
| release：缺 `--name` 且缺 `--all`，或两者同时指定（参数非法） | 1 | `❌ ...` → stderr |
| visualize-relations：关系文件不存在 / JSON 解析失败 / 关系数据非法 | 1 | stdout 保留 `{"success": false, "error": ...}` + `❌ {error}` → stderr |
| profile：DataFrame 不存在 / 画像执行错误 / `--max-group-ratio` 超出 (0, 1] 区间（参数非法） | 1 | stdout 保留 `{"success": false, "error": ...}` + `❌ {error}` → stderr |
| 未预期异常（observe 入口兜底） | 1 | `❌ 执行失败: ...` → stderr（不裸奔 traceback） |

约定与 query 一致：成功 0 / 失败非 0（统一 1）。失败时 stdout 的结果 JSON 契约向后兼容——保留既有字段（`success: false, error: ...`），仅额外向 stderr 输出 `❌` 错误并以退出码 1 结束；stdout 不出现 `❌` 前缀。工具层（`load_dataframe` / `render_chart` / `release_dataframe` / `visualize_relations` 等）保持 `{'success': True/False}` 返回契约不变，由 CLI 层统一把 `success: false` 转换为退出码 1。
