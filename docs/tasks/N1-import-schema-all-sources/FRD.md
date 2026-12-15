# N1 功能需求文档：meta import-schema 支持全部已配置数据源类型

> 本文件是 govio 仓库（`chenxinma/govio`）改动任务的**功能需求文档（FRD）**，自包含、可直接作为实现任务的输入。
> 来源：GitHub issue [#30](https://github.com/chenxinma/govio/issues/30)（正文为需求权威，本文是其落定版 + owner 决策）。
> 归属：`docs/task-plan.json` → round9 → N1。

## 1. 背景与目标

「按数据源名称一键导入元数据」目前只有 DuckDB 能用：`govio-cli meta import-schema --datasource <name>` 读 `config.datasources[name].url`，非 `duckdb://` 直接拒绝（`src/govio/cli/meta/commands.py:218-235`，`❌ import-schema 仅支持 DuckDB 数据源`）。

元数据抽取能力本身齐全——`meta meta --source duckdb|mysql|postgres|trino` 配合 `mysql_loader.py` / `postgres_loader.py` / `trino_loader.py` 都能导出。非 DuckDB 用户被迫两步手工：拼一个**含明文密码**的 `--db` URL 跑 `meta meta`，再跑 `meta graph`。这既体验差，也和「凭据不进 argv / 不进上下文」纪律冲突。

限制根因不是能力缺失，而是 `import-schema` 没做两件事：

1. **没有按 URL scheme 分发 source 类型**（DuckDB 分支写死 `source="duckdb"`）；
2. **没有处理 config 里的脱敏 URL**：`onboard.py:121-131` 落盘时 `url` 密码被打码、真实密码存 `encrypted_password`（Fernet）。DuckDB 无凭据故文件路径直用；MySQL/Postgres/Trino 的脱敏 URL 连不上，需解密回填——`govio/crypto.py` 已有 `decrypt_value` + `reconstruct_url`（observe 侧 `observe_data/config.py` 已在用），meta 侧未接。

下游已知影响：govio-map GUI「一键导元数据」透传该限制（`server/onboarding.ts:589-594`，`errorKind=unsupported`）。govio-map 侧改造由 owner 另行排期，本任务不碰 GUI。

**目标**：对所有 onboard 已配置且受支持的数据源类型（duckdb/mysql/postgres/trino），`import-schema --datasource <name>` 一步完成元数据导入。

## 2. CLI 契约（旗标不变，行为扩展）

```
govio-cli meta import-schema --datasource <name> --schemas <s1,s2> --output <dir>
  [--mode update|rebuild|clear] [--wait] [--fail-fast] [--report <path>] [--assets-dir <dir>]
```

既有旗标语义逐字不变（`--mode` / `--wait` / `--fail-fast` / `--report` / `--assets-dir`）。唯一变化：`--datasource` 的取值范围从「仅 DuckDB」扩到全部受支持 scheme。

一步式语义与现状一致：CSV 导出 → 图库更新 → assets → 校验报告（复用 `step_meta_export` → `_update_graph` 管线），与手工两步式 `meta meta` + `meta graph` 结果等价，CSV 幂等行为不变。

## 3. scheme → source 分发

| URL scheme（归一后） | source | loader | 备注 |
|---|---|---|---|
| `duckdb` | `duckdb` | `duckdb_loader` | 现状不变，URL 为文件路径 |
| `mysql`（含 `mysql+pymysql`） | `mysql` | `mysql_loader` | 需密码回填 |
| `postgresql` / `postgres`（含 `+psycopg`） | `postgres` | `postgres_loader` | 需密码回填 |
| `trino`（含 `trino+http` / `trino+https`） | `trino` | `trino_loader` | 需密码回填；URL 路径为 catalog，schema 由 `--schemas` 指定（见 `cli/meta/common.py:105-121`），该约定保留 |

实现要求：

- 分发依据是**归一后的 scheme**：剥掉 `+driver` 后缀再匹配（`postgresql+psycopg://` → `postgresql`，`trino+https://` → `trino`）。
- 归一规则**单点化**（owner 决策 5-A）：抽根级共享模块 `src/govio/dburl.py`（与 `govio.crypto` / `govio.fsutil` / `govio.locks` / `govio.errors` 同属基座层，import-linter 包间契约不覆盖），提供 `normalize_scheme(url) -> str` 与 `scheme_to_source(scheme) -> str | None`；`observe_data/core/database.py:31-55` 的既有 URL 归一逻辑改为复用该模块（对外行为不变），避免两处规则漂移。
- 不支持的 scheme（如 `oracle://`、`hive://`、`sqlite://`）走 §6 错误分支。

## 4. 密码回填流程与凭据纪律

1. 读 `config.datasources[name]`（`ConfigManager`），取 `url`（脱敏）与 `encrypted_password`。
2. 若 URL 的 userinfo 部分已带明文密码（用户手工配置未脱敏），直接使用，不重复回填。
3. 否则 `govio.crypto.decrypt_value(encrypted_password)` + `govio.crypto.reconstruct_url(url, password)` 在**进程内**回填真实连接 URL，随即传给 loader。
4. 回填后的 URL 只存在于 CLI 进程内存：

**凭据纪律（本任务核心约束，违反即不合格）**：

- 明文密码**不得**出现在 argv、stdout、stderr、日志、进度输出、异常堆栈、traceback；
- 任何报错（含连接失败）里出现的 URL 必须是**脱敏后**的（复用 `parse_password_from_url` 同款打码口径）；
- 不提供任何「打印回填后 URL 便于排查」的调试输出；测试用例须有「输出中不含明文密码」的断言。

## 5. 配置异常分支

| 情形 | 报错（stderr，`❌` 前缀风格与现状一致） | 退出码 |
|---|---|---|
| 数据源名不存在 | 列出已配置数据源名，提示 `onboard --add-datasource` | 1 |
| URL 缺失/为空 | 可读报错，指出配置项 | 1 |
| 脱敏 URL 且缺 `encrypted_password` | 提示重新 `onboard --add-datasource --overwrite` 配置凭据 | 1 |
| `decrypt_value` 失败（密钥不匹配/密文损坏） | 提示密钥不匹配，重新配置凭据；**不得**回显密文/密码 | 1 |
| scheme 不在支持清单 | 列出「已配置类型 vs 支持类型」（duckdb/mysql/postgres/trino），提示回退两步式 `meta meta` | 1 |
| 连接失败 | 报错中 URL 已脱敏；提示检查网络/账号 | 1 |

所有错误分支：可读一行式报错，不抛堆栈。

## 6. 测试要求

- **单测**（新增 `tests/test_import_schema_dispatch.py` 或按现有命名惯例）：
  - scheme 分发表：含 `postgresql+psycopg://`、`trino+https://`、`mysql+pymysql://` 归一与分发；
  - 密码回填：脱敏 URL + `encrypted_password` → loader 收到正确 URL（打桩断言，不真连库）；
  - §5 全部错误分支各至少一例；
  - **凭据泄漏断言**：捕获 stdout/stderr/日志，断言不含明文密码；
  - DuckDB 路径零回归（含 `--schemas` 校验、可导入 schema 列表提示）。
- **集成（wslc 真实库端到端，owner 决策 4）**：沿既有 `integration` 标记惯例（`tests/conftest.py` 的 `GOVIO_REAL_DB=1` 才执行），用 wslc 起 `mysql:8` / `postgres:17` / `trino:483` 容器（宿主端口 13306/15432/18080 映射，用完 `wslc stop/remove` 清理），对三种数据源各跑一遍 `import-schema --datasource <名>` 端到端，断言与手工两步式 `meta meta` + `meta graph` 等价。
- 既有 `tests/test_meta_idempotent.py`、`tests/test_import_report.py` 零回归；全量 `uv run pytest tests/` 绿。
- 门禁三连：`uv run ruff check .`、`uv run ruff format --check .`、`uv run pytest tests/`。

## 7. 文档同步（AGENTS.md 同步规则）

| 变更 | 文档 |
|---|---|
| `import-schema` 行为扩展 | `docs/specs/cli.md`（`import-schema` 小节；修正「Exception: reads config.datasources to resolve the DuckDB file path」表述） |
| 新增根级模块 `govio/dburl.py`、loader 分发 | `docs/specs/metadata.md`、`AGENTS.md` 文件组织注释、`docs/specs/README.md` |
| skill 命令速查 | `skills/govio-meta/SKILL.md`（「仅 DuckDB」措辞与命令速查） |

## 8. 非目标（本期不做）

- 不新增数据源类型（oracle/hive 等仍走 `meta meta` 手工路径）。
- 不改 `meta meta` 参数形态与 `--db` 语义（旗标逐字节兼容是 A4 FRD 硬约束）。
- 不动 onboard 配置存储格式（`url` 脱敏 + `encrypted_password` 结构保持不变）。
- 不改 govio-map GUI（owner 另行排期）。

## 9. 验收标准

- [ ] 已配置 mysql/postgres/trino 数据源，`import-schema --datasource <名>` 一步完成 CSV 导出 + 图库更新 + assets + 校验报告，与手工两步式等价（wslc 真实库验证）
- [ ] DuckDB 现有行为零回归
- [ ] `ps`/argv/stdout/stderr/日志不出现明文密码；连接失败报错 URL 已脱敏（有断言）
- [ ] 脱敏 URL、缺 `encrypted_password`、解密失败各有可读报错
- [ ] 不支持 scheme/类型返回可读引导（含支持清单），退出码非 0
- [ ] scheme 归一单点化：`observe_data/core/database.py` 与 meta 分发共用 `govio/dburl.py`，无第二份规则
- [ ] 既有旗标行为不变；既有测试零回归；门禁三连绿
- [ ] §7 文档同步完成

## 10. 交付物

代码改动 + 测试 + §7 文档 + `docs/tasks/N1-import-schema-all-sources/progress.md` 与 `status.json`（过程记录与完成状态，实现方写入）。
