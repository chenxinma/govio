# Govio Spec Documentation

Govio (Governance + IO) is a data governance knowledge graph platform. It extracts metadata from relational databases, builds graph structures, and provides data standard recommendation via collaborative filtering.

- **Version**: 0.9.4
- **Python**: >= 3.13
- **Build**: hatchling
- **CLI**: `govio-cli` -> `govio.cli:main`

## Module Specs

| Module | Spec | Description |
|---|---|---|
| `govio.graph` | [graph.md](graph.md) | Graph backends (FalkorDB, Ladybug), CSV loaders (bulk import), Ladybug 代际指针（copy-on-write + CURRENT 切换） |
| `govio.metadata` | [metadata.md](metadata.md) | Metadata loading (TDS/DuckDB/MySQL/PostgreSQL/Trino loaders), recommendation, metric definition caliber conflict check, node ID generation, import validation report |
| `govio.core` | [core.md](core.md) | Graph factory, asset generation, SQL builder |
| `govio.cli` | [cli.md](cli.md) | CLI entry points and subcommands |
| `govio.observe_data` | [observe-data.md](observe-data.md) | Data observation, comparison, exploration, charting, SQL 只读防护（sql_guard） |
| `govio.crypto` | (inline) | Credential encryption/decryption for config passwords（含报错脱敏 mask_password） |
| `govio.dburl` | (inline) | 数据库连接 URL scheme 归一（剥 +driver 后缀）与 source 分发表（meta import-schema 与 observe URL 归一共用） |
| `govio.dbtest` | (inline) | 连接测试标准化（`test_connection` 建连实测 SELECT 1 返回 `ConnectionTestResult`；onboard --test-datasource / 交互流 / `DatabaseManager.ping` 复用；超时按方言尽力注入，报错分类「连不上」/「探测失败」+ 一行脱敏，见 [observe-data.md](observe-data.md#goviodbtest--连接测试标准化基座层)） |
| `govio.errors` | (inline) | 并发锁错误分类与退出码契约（GovioLockError=5 / GovioLockFatal=6） |
| `govio.locks` | (inline) | 跨平台进程级 advisory 锁（Windows msvcrt / POSIX fcntl，持锁者身份记录） |
| `govio.fsutil` | (inline) | 崩溃安全原子替换与读取（Windows 句柄竞争退避重试） |
| Data Model | [data-model.md](data-model.md) | Node types, edge types, CSV conventions（由 `src/govio/graphmodel.py` 元模型生成，CI `--check` 防漂移） |
| Configuration | [config.md](config.md) | Config file format, datasource definitions, meta config |
| Packaging | [install.md](../install.md) | 分发打包（`packaging/` 包源 + `scripts/` 打包脚本）：skills zip（`package_skills.py`）、pi 扩展（`scripts/package_pi_extension.py`）、DeepSeek Harness 插件（`scripts/package_harness_plugin.py`）；排除规则与版本注入由 `scripts/_packaging_common.py` 统一实现，三支脚本复用；仅 `skills/govio/assets/` 是派生数据（`.gitignore` 忽略 + 打包排除），`skills/govio-observe/assets/` 属 skill 自带资源（`.gitignore` 例外放行、随包分发） |

## CI 与分发构建验收

常规 `lint`（ruff check/format、import-linter、data-model --check）与双平台 `test` 门禁保持不变；
独立 `distribution` job 增加以下构建防线，不改 govio-cli 或壳层运行行为：

- 在 Git 已跟踪的分发输入中实跑 `package_skills.py`、`scripts/package_pi_extension.py`、
  `scripts/package_harness_plugin.py`，核对产物结构、源文件逐字节一致、默认/覆盖版本注入与重复构建一致。
  `tests/test_distribution_ci.py` 同时锁定通用 skills zip 的现有 **21 条目与确切名称**（保留
  `govio-observe` 自带资源、排除 `govio/assets`），并以临时删失资源的反向用例验证门禁会红。
- pi：`node --experimental-strip-types --check packaging/pi/extensions/govio-tools.ts`，只校验 TypeScript
  语法，不加载宿主；Node.js 22 在 CI 提供该能力，pi 包不新增开发依赖。
- DeepSeek：在 `packaging/deepseek` 执行 `npm install --ignore-scripts --no-audit --no-fund` 与
  `npx --no-install tsc -p .`，strict 编译通过且生成的 `lib/` 与入仓产物一致；安装生成物不入仓。

这些门禁不覆盖 pi 宿主安装/升级后的 assets 存续、DSH 安装/卸载或 npm 发布，相关待实测边界仍见
`docs/install.md` 与 `docs/tasks/T1-distribution-design/design.md` §8。

## Skills

Govio ships with AI assistant skills under `skills/`:

| Skill | Description |
|---|---|
| `govio` | 主控 Skill，需求识别与路由入口 |
| `govio-meta` | 知识图谱维护（导入元数据/应用/标准/关系/指标、图更新、推荐标准） |
| `govio-query` | 元数据/指标查询（Cypher/Python 查询、SQL 组装） |
| `govio-observe` | 数据探查与比对（加载、探索、比对、图表） |
| `govio-eda` | EDA 探索性数据分析（4 阶段探查流程） |
| `govio-reconcile` | 多源数据对账（实体集合 + 关联链 + 筛选口径，5 阶段流程） |

## Dependencies

| Package | Purpose |
|---|---|
| pandas | Core data manipulation |
| sqlalchemy | Database abstraction (TDS, MySQL) |
| networkx | 关系图可视化（observe visualizer；非图库后端） |
| falkordb | FalkorDB graph client |
| falkordb-bulk-loader | Bulk CSV import to FalkorDB |
| ladybug | Embedded local graph database (.lbdb files) |
| scikit-learn | TF-IDF vectorization, cosine similarity |
| openpyxl | Excel file reading |
| jsonschema | JSON Schema validation |
| duckdb | DuckDB data source |
| datacompy | DataFrame comparison（锁 `<1.0`：1.x 移除 `datacompy.core`、`Compare` 改名 `PandasCompare`，`core/comparator.py` 迁移前不兼容） |
| pyyaml | YAML config I/O |
| tqdm | Progress bars |
| questionary | Interactive CLI prompts |
| matplotlib | Chart rendering (bar/line) |
| trino | Trino database connector |
| pymysql | MySQL database connector |
| psycopg[binary] | PostgreSQL database connector (psycopg3) |
| dotenv | Environment variable loading (.env) |
| cryptography | Password encryption for config |
| sqlparse | SQL tokenizer for metric caliber conflict check (aggregate/WHERE/star extraction) |

依赖版本由入仓的 `uv.lock` 锁定（78 个包，以 PyPI 为基准）；`pyproject.toml` 显式声明 PyPI 为默认 index，以免开发机的用户级镜像配置把 lock 里的 registry 改写掉；CI 用 `uv sync --group dev --locked` 严格按 lock 安装。两个必要的版本上限：`datacompy<1.0`（见上表）、`ruff<0.16`（formatter 版本必须锁，否则 `ruff format --check` 门禁不稳定）。
