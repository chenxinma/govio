# A1 功能需求文档：round8 架构安全网（import-linter 门禁 + ADR + skills↔CLI 契约测试）

> 本文件是 govio 仓库 round8 架构精简任务子任务 A1 的**功能需求文档（FRD）**，自包含。
> 归属：`docs/plans/2026-12-07-round8-implementation-brief.md` §A1（范围/验收）与其文末决策记录
> D6/D7（golden 基准来源、import-linter dev 依赖，均已拍板）。
> 方案与关键决策见同目录 [design.md](design.md)；过程记录见 [progress.md](progress.md)。

## 1. 背景与目标

round8 的 A2–A7 是**删除性/收敛性重构**（networkx 裁剪、graphmodel 单一源、仓储化、B′ 收敛等）。
A1 不改任何运行时行为，只架设三道护栏，保证重构期间架构约束与对外契约不回退：

1. **import-linter 依赖规则**进 CI（第四道门禁）；
2. **ADR**（架构决策记录）机制 + 首批 3 篇历史决策补记；
3. **skills↔CLI 契约 golden 测试**：把 4 个 Agent API 的输出形状固化，改坏即红。

全局约束（简报开头）适用：CLI 输出契约逐字节不变、三门禁全绿、依赖仅新增 import-linter（D7）、
uv.lock 双源纪律、代码/契约变更同步 specs（本任务无运行时/技能变更，故 specs 不动）。

## 2. R1：import-linter 依赖契约 + CI 第四道门禁

### 2.1 契约需求（三组，全部用 import-linter `forbidden` 合约表达，连间接 import 一起拦）

| # | 契约 | 含义 |
|---|---|---|
| a | `govio.observe_data.core` 不得 import `govio.observe_data.tools` | `observe_data.tools → observe_data.core` 单向 |
| b | `govio.core` / `govio.graph` / `govio.metadata` / `govio.observe_data`（含全部子包）不得 import `govio.cli` | `govio.cli → govio.{core,graph,metadata,observe_data}` 单向 |
| c | 以 round8 现状为基线锁住 core/metadata/graph 三方互不新增反向边 | 见 2.2 基线 |

（c）的精确禁边集合（基线无边，故一律禁止双向）：

- `govio.core` → `govio.metadata`
- `govio.metadata` → `govio.core`、`govio.metadata` → `govio.graph`
- `govio.graph` → `govio.core`、`govio.graph` → `govio.metadata`

**存量允许**：`govio.core` → `govio.graph`（graph_factory / assets_generator 现有边）保持可用，
不新增合约去封它；将来也不得由此扩出 core↔metadata、metadata↔graph 的新边。

### 2.2 现状基线（2026-12-07 在 0.8.2 代码上实测的包间 import 边）

| 边 | 现状 | 去向 |
|---|---|---|
| cli → core / graph / metadata / observe_data | 存在 | 允许（契约 b 正向） |
| core → graph | 存在（2 处） | 允许（基线） |
| metadata ↔ core、metadata ↔ graph、graph → core | **无边** | 契约 c 禁止 |
| observe_data.tools → observe_data.core | 存在 | 允许（契约 a 正向） |
| observe_data.core → observe_data.tools | **无边** | 契约 a 禁止 |
| 其余各包 → cli | **无边** | 契约 b 禁止 |

### 2.3 根级共享模块（基座）说明

`govio.errors` / `govio.fsutil` / `govio.crypto` / `govio.locks` 是根级共享模块（基座），
被各包自由引用，**不纳入包间契约**（契约 b/c 的 source/forbidden 只列四个包及其子包）。
原则性约束（人工纪律，import-linter 无法预锁尚未存在的模块）：**将来新增根级共享模块同样
不得引入包间新边**（如让 `govio.core` 经新模块间接依赖 `govio.metadata`）。该原则写入
design.md 与 ADR-001 的后果一节。

### 2.4 配置与依赖

- 契约配置落 `pyproject.toml` 的 `[tool.importlinter]`（含 `[[tool.importlinter.contracts]]`）；
- dev 依赖新增 `import-linter`（**D7 已批准**；版本锁定见 design.md §1）；
- `uv.lock` / `uv.lock.pypi` 按 AGENTS.md 双源策略刷新，**提交前最后一步**执行，
  `git diff uv.lock` 复核 registry 全为 `pypi.org` / `files.pythonhosted.org`。

### 2.5 CI 第四道门禁

`.github/workflows/ci.yml` 新增 `lint-imports` 门禁（与 `ruff check` / `ruff format --check` /
`pytest` 并列，四道全绿才算过）；本地等价命令 `uv run lint-imports` 全绿。

## 3. R2：ADR（架构决策记录）

### 3.1 机制

- 新建 `docs/adr/` 目录；
- 模板文件固定**五段**：标题 / 状态 / 背景 / 决策 / 后果；
- 状态取值语义由模板定义（本轮用「已接受」）。

### 3.2 首批 3 篇（均为历史决策补记）

| 编号 | 内容 | 素材来源 | 状态 |
|---|---|---|---|
| ADR-001 | CSV 协议 → 导出格式（含 FalkorDB 数值 ID 历史成因：早期 FalkorDB/Redis 要求全局唯一数值 ID，CSV 是「凑齐全量 → 统一导入分配 ID」的暂存协议；node_id 改为确定性 10 位字符串 ID 后约束已解除） | 讨论稿 §0「CSV 协议的历史成因」 | 已接受 |
| ADR-002 | Ladybug copy-on-write 代际指针（CURRENT 原子切换 + GC 保两代；收编 `docs/specs/graph.md` 现有描述） | docs/specs/graph.md「Ladybug Generation」并发契约 | 已接受 |
| ADR-003 | 查询面 exec 移除、纯 Cypher（删 `cmd_networkx`——src/ 唯一 `exec()` 点；查询面收敛为 Cypher） | 简报 A2 修改清单、讨论稿附录 §7 | 已接受（落地随 A2） |

## 4. R3：skills↔CLI 契约 golden 测试

新文件 `tests/test_skill_cli_contract.py`，golden 基准落 `tests/golden/`（含 `tests/golden/inputs/`
输入夹具）。基准来源（D6 拍板）：`skills/govio-query`（及 govio-observe）的 JSON 格式文档 +
`tests/regression/` 现有快照 + `docs/specs/cli.md` 的输出契约小节。

### 4.1 通用纪律

- **只锁形状**：字段名、类型、枚举、摘要行格式、退出码、stdout/stderr 双路归属；
  **不锁**数据值、指标判定内容、任何 A2 将删除的 networkx 行为（exec/位置键兜底、GML 文案、
  Python DSL）；基准含 networkx 专属内容时只取通用形状；
- **唯一逐字节例外**：`sql build` 的 SQL 文本 golden（简报该条目明说「SQL 文本」，且 A6 验收
  要求「golden SQL 逐字节锁定、重构前后输出一致」，A1 提供该基准文件）；
- 契约测试与后端解耦：`query` 面打桩 Ladybug 图接口（输出形状与后端无关，且避免与 A2 的
  `tests/regression/` GML→Ladybug 夹具迁移互相牵扯）；`observe` 面用真实 DuckDB（纯 pip 依赖）；
  `sql caliber` 面打桩图读取（同 `tests/test_caliber_cli.py` 既有做法）。

### 4.2 四个 Agent API 的锁定点

#### 4.2.1 `sql build` 输出

| 锁定项 | 内容 |
|---|---|
| SQL 文本 | 固定输入 `tests/golden/inputs/query_build_basic.json`（skills/govio-query JSON 请求格式）→ stdout 与 `-o` 文件内容均与 `tests/golden/sql_build_basic.sql` **逐字节一致**（`-o` 时 stdout 为空） |
| 退出码 | 成功 0；坏输入 1 |
| 双路 | 错误只落 stderr，前缀契约 `错误：JSON 解析失败：` / `错误：文件不存在：` / `错误：SQL 组装失败：`；stdout 为空 |

> **核对记录**：现契约中 `sql build` **无独立摘要行**（stdout 即 SQL 文本本身，`-o` 时 stdout 为空；
> 已与 `src/govio/cli/sql.py` 与 `docs/specs/cli.md` §sql.py 核对）。若简报括号中「stdout 摘要行」
> 指 `query` 的 `Result output:` 摘要行，则归属 4.2.4；如需给 build 新增摘要行属新增行为，超出 A1 范围。

#### 4.2.2 `sql caliber` 输出

| 锁定项 | 内容 |
|---|---|
| 形状 | stdout **单行 JSON** `{"results": [{"metric", "status", "differences"}]}`，序列化为 `json.dumps(..., ensure_ascii=True)` 默认分隔符（测试用 loads→dumps 往返逐字节复核）；顶层键序 `["results"]`，条目键序 `["metric","status","differences"]` |
| 字段类型 | `metric`：object，键为 `id`/`code`/`name` 的子集（缺失键省略纪律），值 string；`status`：`consistent`/`conflict`/`unknown`；`differences`：数组，条目键 `aspect`/`expected`/`found`（必有，string）+ `detail`（可选，string） |
| 退出码 | 比对完成（含 conflict/unknown、含图谱未找到指标降级）0；坏输入（缺 SQL/缺 `--metric`/文件不存在/配置错误）1 |
| 双路 | 错误只落 stderr（`错误：…` 前缀）；stdout 为空 |

#### 4.2.3 `observe` 系列输出（`{"success": bool, "error"?}` 形状族）

| 锁定项 | 内容 |
|---|---|
| 信封族 | stdout 一律是 indent=2 的 JSON 对象；`success: bool` 必有；失败 → 必有 `error: string`（且仅此两键）；成功 → 无 `error` |
| 成功变体（字段名/类型） | `load`：`name`/`rows`/`columns`/`column_info[{name,dtype}]`（`-o` 时加 `output_file`；`--memory` 时加 `source_tables`）；`info --name`（show）：`name`/`rows`/`columns`/`schema[{column,dtype}]`/`sample`；`release`：`message`（`--all` 时 `released[]`+`count`）；`chart`：`output`；`compare`：`schema`/`data` 两个对象 |
| 失败变体 | `{"success": false, "error": "<非空 string>"}`（load 失败、DataFrame 不存在等），退出码 1 |
| 双路 | 结果 JSON 落 stdout；失败时 stderr 另有 `❌ …` 行；退出码 成功 0 / 失败 1 |
| -o 文件 | JSON records 数组（UTF-8、缩进 2、键为列名） |

#### 4.2.4 `query` 输出

| 锁定项 | 内容 |
|---|---|
| 摘要行 | `tests/golden/query_summary_line.pattern`（正则，命名组 `path`/`rows`/`columns`）：`Result output: <path> rows: <N> columns: <JSON数组>`，全 ASCII |
| JSONL 文件 | UTF-8、一行一 JSON 对象（键=列名，值为 JSON 标量/空）、行数=摘要行 `rows`、每行键集=摘要行 `columns`；单行记录形状见 `tests/golden/query_result_record.schema.json` |
| 内联 | 行数 ≤ 内联阈值（50）时 stdout 摘要行后追加一行内联 JSON（= 文件全部记录）；超阈值只有摘要行 |
| 空结果 | stdout 仅 `Data not found.`，不写结果文件，退出码 0 |
| 双路 | 错误文案 stdout 原文 + stderr `❌ ` 前缀行（双路），退出码 1（如缺 `-c`） |

### 4.3 golden 文件清单（落位 `tests/golden/`）

```
tests/golden/
├── inputs/
│   └── query_build_basic.json        # sql build 输入（skills JSON 请求格式）
├── sql_build_basic.sql               # sql build SQL 文本逐字节 golden（兼 A6 基线）
├── sql_caliber_results.schema.json   # caliber 单行 JSON 形状（JSON Schema）
├── observe_envelope.schema.json      # observe 形状族（信封 + 各成功变体，$defs 分变体）
├── query_summary_line.pattern        # query 摘要行正则（单行文本）
└── query_result_record.schema.json   # query JSONL 单记录形状（JSON Schema）
```

### 4.4 反向验证（验收要求）

故意改坏一处形状 → 对应契约测试变红 → 还原 → 全绿；过程与命令记录进 progress.md。
计划两处：① `query` 摘要行 `rows:` 改 `rows=`；② `sql caliber` 顶层键 `results` 改 `result`。

## 5. 验收清单

- [ ] `uv run lint-imports` 全绿（三组契约生效且基线通过）
- [ ] CI 配置含第四道门禁 `lint-imports`
- [ ] `docs/adr/` 含模板 + ADR-001/002/003（五段、状态「已接受」）
- [ ] `tests/test_skill_cli_contract.py` 覆盖 4 个 API 形状，golden 在 `tests/golden/`
- [ ] 反向验证：改坏形状测试红、还原后绿（progress.md 有记录）
- [ ] 四门禁全绿：`uv run ruff check .` / `uv run ruff format --check .` /
      `uv run pytest tests/`（634+ 存量用例不破坏）/ `uv run lint-imports`
- [ ] `uv.lock` + `uv.lock.pypi` 双源纪律（registry 全 PyPI 标准源）

## 6. 范围与边界

- **可改**：`pyproject.toml`、`.github/workflows/ci.yml`、`docs/adr/`、
  `tests/test_skill_cli_contract.py`（含 `tests/golden/` golden fixtures）、
  `docs/tasks/A1-architecture-guardrails/`、`uv.lock` + `uv.lock.pypi`（仅因 import-linter）。
- **禁改**：`docs/task-plan.json`、`docs/roadmap.md`、`docs/specs/README.md`（整合者统一维护）；
  如需变更写进 progress.md「待整合者同步」。
- **明确不做**：任何运行时行为变更；OpenLineage/可观测性（backlog B6）；
  不锁 compare/explore/visualize-relations 的成功载荷内部形状（工具层已有单元测试，
  A1 只锁信封族与文档明文的字段名）。

## 7. 兼容性约束

- CLI 输出契约逐字节不变——本任务只**观测**并固化现状，不改任何输出；
- `tests/test_skill_cli_contract.py` 与 A2 解耦：不依赖 `tests/regression/` 的 GML 夹具
  （query 面打桩、observe 面自带 DuckDB 夹具），A2 迁移回归夹具时本文件零改动；
- import-linter 合约以 round8 开工现状为基线，A2 删除 networkx 模块只会减少边，不会破约。
