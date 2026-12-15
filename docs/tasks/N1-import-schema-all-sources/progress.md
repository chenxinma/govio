# N1 进度记录：meta import-schema 支持全部已配置数据源类型

> 任务：GitHub issue #30（FRD：本目录 `FRD.md`）。分支 `feat/issue-30-import-schema-all-sources`，
> 基于 main @ 2b3f86d。

## 实现过程

1. **通读 FRD / AGENTS.md / 现状**：`cmd_import_schema`（commands.py）原实现写死
   `source="duckdb"` 且非 `duckdb://` 直接拒绝；`_build_metadata_loader`（cli/meta/common.py）
   已能构造 mysql/postgres/trino loader；`govio.crypto` 的 `decrypt_value` + `reconstruct_url`
   在 observe 侧（`observe_data/config.py`）已被使用，meta 侧未接。
2. **scheme 归一单点化**：新建根级 `src/govio/dburl.py`（与 crypto/fsutil/locks/errors 同属基座层），
   提供 `normalize_scheme(url)`（取 `://` 前 scheme、剥 `+driver` 后缀、小写）与
   `scheme_to_source(scheme)`（duckdb/mysql/postgres/postgresql/trino → source，其余 None）。
   `observe_data/core/database.py` 的 `_resolve_sqlalchemy_target` 改为复用 `normalize_scheme`，
   对外行为不变（`tests/test_observe_multi_db.py` 全部参数化用例不改一字仍绿）。
3. **密码回填与凭据纪律**：`cmd_import_schema` 经 `_resolve_connection_url` 在进程内完成
   `decrypt_value` + `reconstruct_url`；URL 已带明文密码（手工未脱敏）时直接使用不重复回填。
   新增 `govio.crypto.mask_password`（与 `parse_password_from_url` 同款 `***` 打码口径），
   用于 `cli/meta/common.py` 的 ValueError 消息（内嵌 URL 一律脱敏）与 `cmd_import_schema`
   对连接/读取异常的一行式脱敏报错。无任何打印回填 URL 的调试输出。
4. **分发与管线复用**：按归一 scheme 分发 `source` 后，复用既有
   `step_meta_export` → `_update_graph` → `_generate_assets` → `_write_import_report`
   管线一步完成；`--mode/--wait/--fail-fast/--report/--assets-dir` 语义逐字不变；
   trino 的 catalog 约定（URL 路径为 catalog、schema 取 `--schemas`）保留。
5. **错误分支（FRD §5 六类）**：全部一行式 `❌` 报错写 stderr + `sys.exit(1)`，不抛堆栈；
   不支持 scheme 报错列出支持清单（duckdb/mysql/postgres/trino）并提示回退两步式
   `meta meta` + `meta graph`。
6. **文档同步**（AGENTS.md 同步规则）：`docs/specs/cli.md`（import-schema 小节、
   「Exception: reads config.datasources ...」表述、`--db` scheme 表补 `postgres+psycopg`）、
   `docs/specs/metadata.md`（新增「URL scheme 归一与 source 分发」节）、
   `docs/specs/README.md`（模块表补 `govio.dburl`）、`AGENTS.md`（文件组织根级模块清单）、
   `skills/govio-meta/SKILL.md`（「仅 DuckDB」措辞与命令速查）。

## 关键取舍

1. **dburl 只提供两个 API**（`normalize_scheme` / `scheme_to_source`，owner 决策 5-A 字面）。
   `database.py` 判定「已限定 +driver 写法」用 `scheme.lower() != normalize_scheme(url)`，
   保证原行为逐字节不变：`mysql+mysqldb://`、大写 `MySQL+PyMySQL://` 等仍原样返回
   （若按归一 scheme 重写会改变既有「已限定驱动写法原样返回」的文档化行为）。
2. **`SOURCE_URL_SCHEMES["postgres"]` 增补 `postgres+psycopg`**（constants.py）：FRD §3
   要求 `postgres`（含 `+psycopg`）走 postgres loader，原集合缺该写法会在
   `_build_metadata_loader` 校验处被拒。属接受面扩展，`meta meta --db` 既有合法输入语义不变。
3. **报错脱敏下沉到 `common.py`**：`_build_metadata_loader` 的 ValueError 原文内嵌裸 `db`
   （含明文密码即泄漏），改为内嵌脱敏 URL + `mask_password` 清洗异常文本；
   该改动同时惠及 `meta meta` 的 `--db` 报错（FRD §4「任何报错中的 URL 必须脱敏」为全局约束）。
4. **cmd 级宽捕获**：`step_meta_export` 内连接/查询异常原样向上传播（会带堆栈），
   `cmd_import_schema` 以 `except Exception` 压成一行脱敏报错（提示检查网络/账号）退出 1。
   DuckDB 意外异常从「裸 traceback」变为「一行报错」，退出码不变（均为 1），属 FRD
   「不抛堆栈」要求的落地，成功路径与 `--schemas` 校验/空结果提示零变化。
5. **FRD 未列的边界**：`encrypted_password` 存在但 URL 无密码位（无法回填）按 FRD §4 步骤 3
   直接走 `reconstruct_url`（其自身语义：无密码位原样返回），最终由连接失败分支兜底，
   未新增第七类错误分支。

## 验证结果

- 单测 `tests/test_import_schema_dispatch.py` 36 passed：scheme 归一/分发表（含
  `postgresql+psycopg`、`trino+https`、`mysql+pymysql`）、密码回填打桩（loader 收到正确
  密码/catalog/http_scheme，不真连库）、FRD §5 六类错误分支各一例、凭据泄漏断言
  （stdout/stderr/日志均无明文密码）、DuckDB 零回归（一步式报告 + `--schemas` 校验 +
  可导入 schema 列表提示）。
- 集成 `tests/test_real_import_schema.py` 3 passed（`GOVIO_REAL_DB=1`，wslc 实跑）：
  mysql:8 / postgres:17 / trino:483 三容器（13306/15432/18080 映射）各跑一遍
  `import-schema --datasource` 一步式，与两步式 `meta meta` + `meta graph` 五个 CSV 产物
  逐行一致、双报告均 pass；用完 `wslc stop` + `wslc remove` 清理（`wslc list` 无残留）。
- 门禁三连：`uv run ruff check .` ✓、`uv run ruff format --check .` ✓、
  `uv run pytest tests/` 750 passed / 21 skipped ✓（含 `tests/test_meta_idempotent.py`、
  `tests/test_import_report.py` 零回归）。
- `uv.lock` 未入提交（本任务未动依赖；提交前已核 `git diff uv.lock` 为空）。

## 遗留问题

1. govio-map GUI「一键导元数据」仍透传旧限制（`errorKind=unsupported`），owner 另行排期
   （FRD §8 非目标）。
2. `pytest.mark.integration` 未在 pyproject 注册（PytestUnknownMarkWarning），与 V4/V5/V6
   现状一致，注册属 pyproject.toml 所有者决策，本任务未动。
3. `meta meta --db` 非法 URL 报错文本由「含裸 URL」变为「含脱敏 URL」（见取舍 3），
   既有测试断言均为子串匹配不受影响。

## PR #32 评审修复记录（2026-12-16，分支 2239184 之上）

PR #32 合并后被撤销，本节记录按 owner 评审意见（7 项风险 + 5 项缺测 + GitGuardian）
的逐条修复；工作于独立 worktree，修复后由父代理重新提交 PR。

### 风险修复

1. **【高｜CodeQL 2 high】凭据路径静态告警**：
   - `cli/meta/steps.py` `step_meta_export` 拆「展示名 / 连接串」两个变量：
     `db_path`（连接串，含密码）只进加载器；新增 `db_display`（脱敏展示名）
     是消息里唯一允许出现的目标标识，空结果守卫不再拼接 `db_path`。
   - `cli/meta/commands.py` 读取失败报错改为 `_report_read_failure`：只输出
     异常类型名 + 分类原因摘要 + 脱敏展示名，**不携带 str(e)**（异常消息可能
     内嵌未脱敏 URL，即使经 mask_password 静态分析也无法证明覆盖所有形态）。
     告警处置建议：若 CodeQL 仍告警，dismiss 依据为「print 语句不含任何由
     连接串/密码派生的值，展示名为 config 脱敏 URL 或纯路径，异常原文不进输出」。
2. **【中】mask_password 编码形态盲区**：`crypto.py` 改为两层防护——密码原样 /
   `urllib.parse.quote` / `unquote` 三形态字面替换兜底 + 文本内嵌 URL 的
   userinfo 段（`scheme://user:<密码>@`）整体正则打码为主（`_URL_USERINFO_RE`）。
3. **【中】异常链 `from e`**：`cli/meta/common.py` make_url 失败改 `from None`
   并统一报错口径（脱敏 URL + 脱敏原因）；`cmd_meta`（两步式）补一行式捕获
   （`_report_read_failure`），与 import-schema 同口径，任何路径都不会打出
   未脱敏 URL 的全栈。
4. **【低】分发与白名单不一致**：`cmd_import_schema` 分发后按
   `constants.SOURCE_URL_SCHEMES` 白名单预检，`mysql+mysqldb` / `postgresql+psycopg2`
   等写法报可读错误（受支持写法清单 + 两步式回退提示，FRD §5 口径），
   不再落入「scheme 与 --source 不匹配」错分支。
5. **【低】宽泛 except**：保留 `except Exception`（FRD §5「不抛堆栈」要求任何
   异常都压成一行），但按 `_CONNECTION_ERRORS`（OSError + 四驱动 DBAPI Error +
   SQLAlchemyError）分类：驱动/网络异常提示检查网络/账号，其余标注为内部缺陷
   （不误报成连接失败）；消息一律保留异常类型名供定位。
6. **【低】duckdb 裸路径**：无 `://` 的输入（如 `./data/local.duckdb`）直接按
   DuckDB 文件路径处理，不再报「URL scheme 不受支持」。
7. **【低｜文档】FRD `--mode` 口径**：`FRD.md` §2 改为实现真值
   `update|rebuild|clear`。

### GitGuardian 安全门

- `tests/test_import_schema_dispatch.py`：`PASSWORD` 改 `secrets.token_urlsafe(12)`
  运行期生成，不落明文字面量；泄漏断言语义不变。
- `tests/test_real_import_schema.py`：`_PASSWORD` 改
  `os.getenv("GOVIO_IT_PASSWORD") or secrets.token_urlsafe(12)`（容器起停与连库
  同进程共用，可用环境变量固定复现）。
- 自查 `grep -rn "sup3r-s3cret-pw\|govio123" tests/ src/` 无结果；为达成该自查，
  另将 3 个既有真实库测试（`test_real_mysql.py` / `test_real_postgres.py` /
  `test_real_observe.py`）的 `os.getenv(..., "govio123")` 缺省明文口令改为
  **必须经环境变量传入**（缺失时 skip 并提示与容器口令一致；GitGuardian 只报了
  上述 2 处，这 3 处是自查命令扫出的同类残留）。
  **操作影响**：对 docs/tasks/V4/V5/V6 建的存量容器跑这几个集成测试时需设
  `GOVIO_MYSQL_PASSWORD` / `GOVIO_PG_PASSWORD`（值与容器创建时的口令一致）。

### 缺测补齐（评审「缺测试」5 项）

- a. `tests/test_meta_cli_sources.py::test_url_error_branches_mask_password`：
  带密码 URL 的错误分支（scheme 不匹配 / malformed / trino 缺 catalog /
  trino 有密码无 user）断言 stderr 无明文密码及其 %40 编码形态；
  `test_import_schema_trino_missing_catalog_masks_password` 覆盖 import-schema 侧。
- b. `tests/test_crypto.py`（新文件）：含 `@` / `:` / `/` / 百分号编码密码经
  parse/reconstruct 往返 + mask_password 三形态/正则打码（含 p%40ss ↔ p@ss 互掩）。
- c. `test_import_schema_driver_suffix_whitelist_precheck`（参数化
  mysql+mysqldb / postgresql+psycopg2）：预检报错含支持写法清单 + 回退提示、
  不落「不匹配」错分支、无明文密码。
- d. `test_import_schema_passes_mode_and_lock_flags_to_graph_pipeline`：
  `--mode` 三取值 / `--wait` / `--fail-fast` 经 import-schema 原样透传
  `_update_graph` 与 `_write_import_report`。
- e. 修复点回归：裸路径 duckdb（`test_import_schema_bare_duckdb_path_without_scheme`）、
  异常链断链 + 报错脱敏（`test_malformed_url_error_has_no_cause_chain_and_masks_password`）、
  空结果消息不进连接串（`test_step_meta_export_empty_guard_message_never_prints_connection_string`）、
  内部缺陷不误报成连接失败（`test_import_schema_internal_error_not_misreported_as_connection_failure`）。
- 既有 `test_import_schema_connection_failure_masks_password` 断言更新：异常从
  RuntimeError 改为 pymysql 驱动异常（真实连接失败形态），新增「异常原文不携带」
  与「类型名保留」断言；其余泄漏断言语义不变。

### 已知尖角（本期不修，建议单独开 issue）

`meta import-schema --mode clear` 直传 `_update_graph` 走重建分支，并**不清空图库**
（清空走 `meta graph --mode clear` → `_clear_graph`）。本期按零回归原样保留，
`test_import_schema_passes_mode_and_lock_flags_to_graph_pipeline` 钉住当前透传行为，
SKILL.md 的 `--mode` 说明已加警示。issue 草案见最终报告。
