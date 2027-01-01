# Roadmap

> 定位：govio 是**无 LLM、可插拔任意 Agent Runtime 的数据治理 skill + CLI**。
> 本路线图按 T7 架构审视（[docs/tasks/T7-architecture-roadmap/design.md](tasks/T7-architecture-roadmap/design.md)）
> 重排：先做工程精简与边界收敛（Phase 3），再做架构精简（Phase 4，2026-12-07 讨论确认），最后功能扩展（Phase 5）。
> 智能化增强不在本路线图：govio 立足 **skill + CLI** 模式为 Agent Runtime 提供治理数据支撑，
> NL→查询优化与可信解释等智能化能力已由同级项目 govio-map（`D:\Work\gov-io\govio-map`）实现。

## Phase 1: 结构定义层 ✅ 已完成

### 元数据知识图谱
**目标：** 将企业元数据（表、字段、应用、数据标准）转化为可查询的知识图谱。

**已完成：**
- [x] 实现 `TDSLoader` 从 TDS（KunDB/MySQL 元数据库）读取表/字段/标准
- [x] 实现 `DuckDBLoader` 从 DuckDB 读取表/字段元数据
- [x] 实现 `MysqlLoader` 从 MySQL `information_schema` 读取表/字段元数据
- [x] 实现 `PostgresLoader` 从 PostgreSQL `information_schema` + `pg_catalog` 读取表/字段元数据
- [x] 实现 `TrinoLoader` 从 Trino `SHOW TABLES` / `SHOW COLUMNS` 读取表/字段元数据（并接入 CLI）
- [x] 实现 `AppInfoLoader` 从 Excel 读取应用清单
- [x] 实现 `StandardLoader` 读取数据标准与贯标关系
- [x] 实现 `RelationshipLoader` 从 JSON 读取表间关系
- [x] 实现 `MetricLoader` 从 JSON 读取指标/维度定义，生成血缘边
- [x] 实现 `StandardRecommender` 数据标准推荐（k-NN 协同过滤）
- [x] 实现 `NetworkXGraph`（GML 文件读写、schema 内省）
- [x] 实现 `FalkorDBGraph`（Cypher 查询、schema 内省）
- [x] 实现 `LadybugGraph`（嵌入式 `.lbdb`，Cypher 兼容）
- [x] 实现 CSV → 图数据库导入流水线（FalkorDB bulk-loader、Ladybug loader、GML builder）
- [x] 实现 `AssetsGenerator` 自动生成 schema.md、metrics_index.md、names/ 索引
- [x] 实现 10 字符字符串节点 ID（`assign_node_ids`、`make_id`）

### CLI 工具链
**目标：** 提供交互式 CLI 覆盖元数据管理全流程。

**已完成：**
- [x] `govio-cli onboard` 初始化向导（图后端选择 + 数据源配置，含非交互式增删数据源与非交互式图后端配置 `--backend`）
- [x] `govio-cli meta` 完整同步管线（元数据 → CSV → 图库 → assets）
- [x] `govio-cli meta` 分步子命令（`meta`/`app`/`rel`/`std`/`compliance`/`metric`/`graph`），已重构为 CLI-only 独立子命令（原 `meta sync` / `meta config` 交互式入口已移除）
- [x] `govio-cli meta meta --source` 多数据源接入：duckdb / mysql / postgres / trino（`--db` 为连接 URL，解析为各 Loader 构造参数）
- [x] `govio-cli meta recommend` 数据标准推荐
- [x] `govio-cli query` 知识图谱查询（Cypher / Python 自适应，结果落 UTF-8 JSONL 文件）
- [x] `govio-cli backend` 查看当前图后端
- [x] `govio-cli -V` 版本查看
- [x] 配置文件格式重构（嵌套 YAML，自动迁移旧格式）
- [x] 数据源密码 Fernet 加密存储

### 数据探查层
**目标：** 在受控安全边界内对数据内容进行探查、比对和可视化。

**已完成：**
- [x] `govio-cli observe load` 从数据源加载 DataFrame
- [x] `govio-cli observe explore` 探查表间关系（列名相似性 + 值重叠推断）
- [x] `govio-cli observe visualize-relations` 生成关系图谱（networkx/JSON）
- [x] `govio-cli observe compare` 比对两个 DataFrame（datacompy）
- [x] `govio-cli observe chart` 从 DataFrame 生成图表 PNG（bar/line）
- [x] `govio-cli observe info` 数据源/DataFrame 信息查询（合并原 show-datasource / list / show）
- [x] `govio-cli observe release` 释放 DataFrame
- [x] `govio-cli sql build` 指标 SQL 组装（从 JSON 规格生成标准 SQL）
- [x] `govio-cli sql caliber` 口径冲突检测（sqlparse 提取 SQL 的聚合/WHERE/裸星号事实，与图谱内指标定义逐项比对）
- [x] ObserveStore 的 DataFrame 存储管理（parquet 落盘 + manifest；原 DataFrameStore 内存单例已无调用方，已删除）
- [x] DatabaseManager 统一连接管理与查询执行（DuckDB / MySQL / PostgreSQL / Trino，SQLAlchemy scheme 归一到统一 `execute_sql` 路径）

---

## Phase 2: Agent 集成层 ✅ 已完成

### Skill 体系
**目标：** 通过 Skills 让 AI Agent 基于治理过的语义路径完成自助数据分析。

**已完成：**
- [x] `govio` 主控 Skill — 意图识别与路由分发
- [x] `govio-meta` — 知识图谱维护（同步、推荐、配置）
- [x] `govio-query` — 元数据/指标查询（应用、表、字段、指标问数）
- [x] `govio-observe` — 数据探查与比对（加载、探索、比对、图表）
- [x] `govio-eda` — EDA 探索性数据分析（4 阶段标准流程）
- [x] `govio-reconcile` — 多源数据对账（5 阶段流程）
- [x] 指标 Playbook — 单指标 + 维度过滤的标准查询流程
- [x] 名称映射机制 — `assets/names/` 中文系统名到标准代码映射
- [x] Skill 与 CLI 命令组对齐重构

### 分发形态
**目标：** skill + CLI 可插拔任意 Agent Runtime，形态差异收敛在宿主注册面。

**已完成：**
- [x] 形态 0：`govio-skills.zip` + `uv tool install govio`（通用基线，适用 Codex / Claude Code 等）
- [x] 形态 1：pi.agent 扩展包（`packaging/pi/`，注册 `govio_cli`/`govio_query` 工具与 `/govio` 诊断命令）
- [x] 形态 2：DeepSeek Harness bundle 插件（`packaging/deepseek/`，同一工具面契约）
- [x] 共享注册契约：skills 单一真源、assets 契约（`<skills-root>/govio/assets`）、govio-cli 适配层契约（argv 子进程、子命令白名单、UTF-8、超时/取消）
- [x] 可重复打包脚本：`package_skills.py`、`scripts/package_pi_extension.py`、`scripts/package_harness_plugin.py`

### Eval 体系
**目标：** 将"感觉更好"转化为可量化的回归检测。

**已完成：**
- [x] 四维评分框架（结果目标 / 过程目标 / 风格目标 / 效率目标）
- [x] eval.md 测试提示词集（路由、元数据查询、指标问数、负向控制、边界情况）

---

## Phase 3: 工程精简与边界收敛 ✅ 已完成

**目标：** 执行 T7 架构审视的精简建议（详见 [design.md](tasks/T7-architecture-roadmap/design.md) §6），
先删冗余、收敛边界，再扩功能。

- [x] 删除未使用的 `mcp` 依赖（`src/`/`tests/`/`scripts/` 无引用；连带移除其传递依赖，`docs/specs/README.md` 依赖表同步）
- [x] `_parse_type` 类型解析三份（trino/mysql/postgres loader）收敛为共享实现（新增 `metadata/type_parser.py`：串式 `parse_type_string` + 属性式 `parse_type_attributes`；三份实现的代表性输入输出快照逐例一致，`tests/test_type_parser.py` 固化等价基线）
- [x] 打包排除规则与版本注入收敛到 `scripts/` 共享模块（新增 `scripts/_packaging_common.py`，`package_skills.py` / `package_pi_extension.py` / `package_harness_plugin.py` 复用；重构前后三支脚本产物逐文件 SHA256 一致）
- [x] `test_package_harness_plugin.py` 从任务目录迁入 `tests/` 常规集（V3 已完成；同轮补齐 `tests/test_package_pi_extension.py`、`tests/test_package_harness_plugin.py` 打包脚本自动化测试）
- [x] 真实库集成测试固化：`tests/test_real_mysql.py` / `tests/test_real_postgres.py` / `tests/test_real_observe.py`（`@pytest.mark.integration`，默认 skip，`GOVIO_REAL_DB=1` 才执行；用 wslc 容器 mysql:8 / postgres:17 / trino:483 验证，用后 `wslc stop` + `wslc remove` 清理，保证无容器时 `uv run pytest tests/` 全绿）
- [x] `cli/meta.py`（1294 行）按子命令域拆文件（切点 `_build_metadata_loader` / 各 `cmd_*`）→ 拆为 `cli/meta/` 包（parser / commands / steps / merge / graph_ops / common / constants），`--help` 与退出码快照逐字节一致
- [x] `metadata/utility.py` 拆分「导出编排 / 推荐入口」两类职责（`metadata/export.py` 的 `make_csv` + `metadata/recommend_entry.py` 的 `data_standard_recommend`，函数体逐字不变、公开签名不变）
- [x] `metadata/gen_networkx.py`（CSV→GML）归属迁移到 `graph/`，同步 spec（`graph/networkx_loader.py`，与 falkordb/ladybug loader 命名对齐；迁移前后 GML 产物逐字节一致）
- [x] observe_data 的 tools/core 分层说明补进 docs/specs/observe-data.md（新增「分层结构（core 与 tools）」：内核符号表、薄层函数—依赖表、调用方向与 `cli/observe.py` 的两条路径）

已停止 / 暂缓的路线（T7 复核，如需重启请先讨论）：

- **MCP 托管数据集服务**（design-thoughts.md 方案一）：observe_data 本地受控执行已覆盖单 Agent 场景，无多 Agent 共享消费方，暂缓
- **Iceberg 文件存储**（方案二）：维持放弃
- **npm 发布通道**（`@govio/pi-package` / `@dsh-external/govio-tools`）：本地/git 分发已够，待外部需求再启
- **DSH developer preview 深度适配**：保持薄壳，不做 typed wrapper 扩展

---

## 工程化基线 ✅ 已完成（v0.7.2 起）

**目标：** 让「本地全绿」等于「可交付」：门禁、依赖锁、分发资源在干净环境里都可复现。

- [x] CI 门禁（`.github/workflows/ci.yml`）：`ruff check .` + `ruff format --check .` + `pytest tests/ -q`，触发于 push main 与所有 PR
- [x] 全仓 `ruff format` 对齐（51 文件，已用逐文件 AST 对比证明为纯格式化）
- [x] `ruff` 锁 `>=0.15.6,<0.16`：formatter 版本不锁则 format 门禁不稳定（实测 0.16/0.17 对同一批代码要重排 29 个文件，文件发现范围 108→213）
- [x] `datacompy` 锁 `>=0.10.0,<1.0`：1.x 移除 `datacompy.core`、`Compare` 改名 `PandasCompare`
- [x] `uv.lock` 入仓（78 包、PyPI 基准），CI 改 `uv sync --locked`：不再全新解析（实测 Resolved 78 packages in 1ms），上游发版不会让 CI 莫名变红
- [x] `pyproject.toml` 显式声明 PyPI 为默认 index：项目级配置压过开发机的用户级镜像配置，防止 lock 里的 registry 被静默改写
- [x] 修复 `.gitignore` 宽泛 `assets/` 规则吞掉 skill 自带资源：干净检出的 `govio-skills.zip` 从 21 条目恢复为 22 条目
- [x] `observe_data/tools` 不再直读内核私有属性（新增 `DatabaseManager.datasources` 只读属性）；删除零调用方的 `DataFrameStore`
- [x] 版本号统一到 0.7.2（packaging manifests + install/README 示例与最低要求）
- [x] v0.7.2 发布：tag + GitHub Release 四资产（whl / tar.gz / govio-skills.zip / chocolate.zip）+ PyPI（owner 手工）；发版清单与步骤见 [release.md](release.md)

### 工程化待办

- [ ] `datacompy` 迁移 1.x（`PandasCompare` + `build_report_data`），迁移后解除 `<1.0` 上限
- [ ] `ruff` 升级到 0.16/0.17 并全仓重排（0.16+ 会把文件发现范围从 108 扩到 213，需评估新增覆盖面）
- [x] CI 扩展（backlog B3）：独立 distribution job 实跑三支打包脚本并校验产物内容、默认/覆盖版本与重复构建一致，pi TS 语法检查、DeepSeek strict 编译与入库 lib 一致；干净分发输入下 `govio-skills.zip` 的 21 条目及确切名称由正反用例锁定（不替代宿主安装/卸载实测）

---

## Phase 4: 架构精简——元数据内核与重复收敛（下一阶段主线，2026-12-07 确认）

**目标：** 精简现有实现（删重复、收边界、降复杂度），不新增功能。按[架构优化讨论稿](plans/2026-12-07-architecture-optimization-discussion.md)落地方向 A「元数据内核」（领域存储 + 端口适配器替换「CSV 协议 + CLI 编排」）与 B′「三处重复收敛」（与 type_parser 收敛同性质）。原方向 B 的机制设计（MetricIR/delta 物化/审定机制/信任信号）已移出至 task-plan backlog。

**已确认决策**（详见讨论稿 §4/附录）：

- **图库后端裁剪**：去除 networkx，仅保留 FalkorDB（服务端）+ Ladybug（嵌入式）；`exec()` Python 查询面随之消失，查询收敛纯 Cypher
- **CSV 降级为导出格式**（FalkorDB 数值 ID 的历史约束已随确定性字符串 ID 解除），内部协议换成 MetadataRepository + ChangeSet
- **摄取波次 DAG**：Wave 1（Datasource/PT/Col/OWNS/HAS_COLUMN 原子批次）→ Standard（独立）→ 贯标（依赖 Col）→ 表关系/指标（依赖 PT/Col）；分类增量 + 删除墓碑 + 级联影响报告
- **语义模型分层**：MetricDef IR（元数据域）+ QueryPlan（执行上下文域），cte_refs/filters 值为绑定不进语义内核
- **「初稿→审定→定稿」**：机器推测权与人定稿权分离，`RELATES_TO`/`COMPLIES_WITH` 只经人员核验产生；本轮仅落行为纠正（`meta recommend` 不直写定稿边），审定机制进 backlog
- **范围纪律**：只做净删除/收敛项；新增能力（即使合理）一律移出至 task-plan backlog，痛点取证后再启

**实施任务**（[task-plan.json](task-plan.json) round8，A1–A8）：

- [x] **A1 架构安全网**（快赢，并行先行）：import-linter 依赖规则进 CI + ADR（首批 3 篇）+ skills↔CLI JSON 契约测试（2026-12-09 完成，四门禁全绿，25 例契约 golden）
- [x] **A2 networkx 后端裁剪**：两后端化，测试迁 Ladybug，breaking 清单与文档同步（2026-12-09 完成，四门禁全绿；networkx 库依赖保留给 observe visualizer）
- [x] **A3 graphmodel.py 单一 schema 源**：CSV 表头/校验规则/data-model.md 生成（2026-12-09 完成，CSV 产物逐字节一致，CI --check 防漂移）
- [x] **A4 MetadataRepository + ChangeSet**：CSV 影子落地 → 仓储化，merge.py 退役（2026-12-09 完成，SQLite 载体，strangler fig 四步，逐字节兼容 + 幂等回归全绿）
- [x] **A5 摄取波次与分类增量**：Wave 依赖强制、分类 diff 键、deleted 诚实 diff（2026-12-09 完成，Wave 违规可读错误 + Wave1 原子性 + deleted 仅进口径报告）

> round8（A1–A7）已于 2026-12-09 全部完成，合并于 `feature/round8-architecture`；breaking 清单（A2+A7）见 `docs/tasks/A2-remove-networkx-backend/release-notes-0.9.0-draft.md`，0.9.0 发版（版本升版 + release notes 归档 + GitHub Release/PyPI）由 owner 按 `docs/release.md` 执行。
- [x] **A6 B′ 三处重复收敛**：表达式归一 / report_ym 约束 / type 词汇单点（纯去重，零新概念）（2026-12-09 完成；caliber time_scope 接线经裁定回落，输出零变更）
- [x] **A7 行为纠正**：`meta recommend` 不直写定稿边 `COMPLIES_WITH`，只产初稿文件（2026-12-09 完成，breaking 随 0.9.0 发版）

**落地顺序**：批次 1（A1/A2/A6 并行）→ 批次 2（A3/A7 并行）→ 批次 3（A4→A5）。工程卫生快赢项（A1）是所有重构的安全网，不依赖其余任务即可先行。

---

## Phase 5: 可信数据分析

### SQL 组装增强
**目标：** 覆盖更复杂的指标查询场景，提升 SQL 生成的准确率和表达力。

- [x] 多指标组合查询（一次请求多个指标共享维度过滤，UNION ALL 合并）
- [ ] 环比/同比分析（自动生成时间偏移 JOIN）
- [ ] 派生指标递归展开（`DERIVED_FROM` 链自动拆解为 CTE）——单层派生已实现（derived CTE），派生引用派生的递归展开未支持
- [x] 聚合排序与 Top-N（`ORDER BY metric_value DESC LIMIT N`，`sql build` 支持 order_by/limit）
- [ ] 维度枚举值自动补全（从图谱中查询维度可选值）

### 数据质量检核
**目标：** 基于数据标准和治理规则，自动执行数据质量检查。

- [ ] 贯标合规检查（`COMPLIES_WITH` 关系驱动的字段级合规验证）
- [ ] 表间一致性检查（基于 `RELATES_TO` 关系的跨表数据比对）
- [ ] 空值率/唯一性/范围等基础质量指标自动计算
- [ ] 检核结果回写图模型（为节点/边附加质量标签）

### Playbook 扩展
**目标：** 从单指标查询扩展到更多高频分析场景。

- [ ] 多指标对比（"本月账单收入 vs 签约额"）
- [ ] 时间趋势分析（"近 6 个月账单收入趋势"）
- [ ] 维度下钻（"按事业部拆分账单收入"）
- [ ] 异常标记（"哪些维度值的指标偏离均值超过 2 倍标准差"）

### CLI 工程化待办
**目标：** 消除元数据导入流程中的现场变通（目录联接、临时库、手工合并 assets）。

- [x] **assets 输出目录可配置**：`meta graph --assets-dir <path>` 参数已实现，默认 `.agents/skills/govio/assets`
- [x] **多份 assets 副本的归并策略**：`--assets-dir` 单一输出目录已消解多副本问题（三种分发形态统一落位 `<skills-root>/govio/assets`，见 install.md）

已评估、暂不实现（T7 复核：维持停止，如需重启请先讨论）：

- `meta meta --schema-alias main=sales`（改名导入）：0.5.5 要求 `--schemas` 写源库真实 schema，命名不一致时告知并停止；改名会牵动 node_id 稳定性与既有图谱迁移
- `meta meta --dry-run`（只读探查规模）：目前由空结果守卫在报错时列出可用 schema 代替

---

## 智能化增强：由 govio-map 承载（不在本路线图）

> 原 Phase 6「智能化增强」（NL→查询的端到端优化：终止策略/上下文记忆/错误自修复/指标消歧；可信解释：异常归因/业务事件关联/反事实分析/结论溯源）已由 **govio-map** 项目（`D:\Work\gov-io\govio-map`）实现。govio 保持 skill + CLI 定位为 Agent Runtime 提供治理数据支撑，本路线图不再规划智能化功能；如有相关需求请在 govio-map 侧跟踪。

---

## 架构总览

```
┌──────────────────────────────────────────────────────────────┐
│                        用户（自然语言）                         │
└────────────────────────────┬─────────────────────────────────┘
                             │
                             ▼
┌──────────────────────────────────────────────────────────────┐
│            Agent Runtime（LLM + Skills，可插拔）                │
│  Codex / Claude Code / pi.agent / DeepSeek harness / …        │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐    │
│  │ govio    │  │govio-meta│  │govio-query│  │govio-eda │    │
│  │ 路由分发  │  │ 图谱维护  │  │ 元数据查询 │  │ EDA 分析 │    │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘  └────┬─────┘    │
│       │             │             │             │            │
│       ▼             ▼             ▼             ▼            │
│  ┌──────────────────────────────────────────────────────┐   │
│  │        分发壳层（薄壳：注册 + govio-cli 子进程转发）      │   │
│  │  skills.zip+uv tool · pi 扩展 · DeepSeek Harness 插件  │   │
│  └──────────────────────────┬───────────────────────────┘   │
└─────────────────────────────┼───────────────────────────────┘
                              │
              ┌───────────────┼───────────────┐
              ▼               ▼               ▼
┌──────────────────┐ ┌──────────────┐ ┌──────────────────┐
│  图数据库后端      │ │  元数据源     │ │  数据源（observe） │
│  FalkorDB        │ │  TDS (KunDB) │ │  MySQL           │
│  Ladybug (.lbdb) │ │  DuckDB      │ │  PostgreSQL      │
│                  │ │  MySQL       │ │  Trino           │
│                  │ │  PostgreSQL  │ │  DuckDB          │
│                  │ │  Trino       │ │                  │
└──────────────────┘ └──────────────┘ └──────────────────┘
```

---

## 关键设计原则

1. **约束优于自由**：Agent 只能沿被治理过的语义路径查数，不能自由发挥
2. **结构化优于非结构化**：知识存在图谱中而非文档中，让 Agent 搜索路径确定且可审计
3. **安全边界分离**：Skill 决定操作意图，CLI 决定数据可见性
4. **Runtime 薄壳适配**：分发形态只做工具注册与 govio-cli 转发，不绑定 harness 私有行为
5. **Eval 驱动迭代**：每次人工修正转化为测试用例，防止回归
