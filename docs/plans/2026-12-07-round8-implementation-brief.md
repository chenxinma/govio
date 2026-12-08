# round8（A1–A7）实施简报

> **性质**：task-plan.json round8 的开工补充文档。子任务启动时由 subagent 在 `docs/tasks/<task-dir>/` 下展开 FRD/design（参照 X33 模式），本简报提供自包含的范围/验收/兼容性约束。
> **依据**：[架构优化讨论稿](2026-12-07-architecture-optimization-discussion.md)（设计真源）、[roadmap.md](../roadmap.md) Phase 4、`docs/task-plan.json` round8。
> **决策状态**：跨任务待确认问题已于 2026-12-07 全部拍板（见文末决策记录），本简报内容为最终版。
> **全局约束**：① 范围纪律——只做净删除/收敛，新增能力一律不做（backlog B6）；② 三门禁本地全绿（`ruff check .` / `ruff format --check .` / `uv run pytest tests/`）；③ CLI 输出契约（stdout/stderr 双路、退出码、JSON 形状）逐字节不变，除非任务明确声明 breaking；④ 依赖不变（networkx 库保留；唯一例外 A1 的 import-linter dev 依赖，已批准）；⑤ 任何动 `uv.lock` 的操作遵循 AGENTS.md 双源策略；⑥ 代码/契约变更按 AGENTS.md 表同步 specs。

---

## A1 架构安全网

**范围**：三道护栏，保护后续删除性重构不回退。

1. **import-linter 依赖规则**进 CI（与 `ruff`/`pytest` 并列第四道门禁）：
   - `govio.observe_data.tools` → `govio.observe_data.core`（单向）
   - `govio.cli` → `govio.{core,graph,metadata,observe_data}`（单向；其余各包不 import `govio.cli`）
   - `govio.core` / `govio.metadata` / `govio.graph` 以现状为基线锁住互不新增反向边
   - 配置落 `pyproject.toml`（`[tool.importlinter]`）；dev 依赖新增 `import-linter`（**已批准**，提交前按双源策略刷新 `uv.lock` + `uv.lock.pypi`）
2. **ADR**：`docs/adr/` 目录 + 模板（标题/状态/背景/决策/后果），首批 3 篇（历史决策补记）：
   - ADR-001 CSV 协议 → 导出格式（含 FalkorDB 数值 ID 历史成因，讨论稿 §0）
   - ADR-002 Ladybug copy-on-write 代际指针（graph.md 现有描述收编）
   - ADR-003 查询面 exec 移除、纯 Cypher（随 A2 落地，可先立"已接受"）
3. **skills↔CLI 契约测试**：4 个 Agent API 形状固化为 **golden files**（基准来源：`skills/govio-query` 的 JSON 格式文档 + `tests/regression/` 现有快照）：
   - `sql build` 输出（SQL 文本 + stdout 摘要行格式）
   - `sql caliber` 输出（`{"results": [{"metric", "status", "differences"}]}` 单行 JSON）
   - `observe` 系列输出（`{"success": bool, "error"?}` 形状族）
   - `query` 输出（`Result output: <path> rows: N columns: [...]` 摘要行 + JSONL 文件格式）

**验收**：CI 四道门禁全绿；契约测试在故意改坏形状时能红；ADR 3 篇入仓。
**明确不做**：任何运行时行为变更；OpenLineage/可观测性（backlog B6）。

---

## A2 networkx 裁剪

**范围**：讨论稿附录 §7 清单为准（删除/修改/保留三张表），要点重申：

- **删除**：`graph/networkx_graph.py`、`graph/networkx_loader.py`、`skills/govio-query/reference-networkx.md`、data-model.md「Graph Output」GML 小节
- **修改**：graph_factory / assets_generator / query（删 `cmd_networkx`=src/ 唯一 `exec()` 点）/ onboard（`--backend networkx`、`--gml-path`）/ main / config 校验 / graph_ops / caliber（`.G` 分支）/ `__init__` 导出 / skills 路由 / 7 处 specs
- **保留**：networkx 库依赖（`observe_data/visualizer.py` 使用）
- **测试迁移**：15+ 文件（含 `tests/regression/`）的 GML 测试后端 → Ladybug 嵌入式（`.lbdb` + 代际）；建议在 `tests/conftest.py` 提供统一 ladybug fixture，逐文件替换后删除 GML fixtures

**breaking 清单**（release notes 素材）：`onboard --gml-path`/`--backend networkx`、`query -c` Python 模式、`NetworkXGraph` 公开导出、`graph.networkx` 配置段。

**存量配置策略（已拍板）**：**实现上不做任何迁移/引导支持**——`graph.backend: networkx` 随枚举收窄自然落到既有校验报错（不支持的 backend，ValueError 文案即可），存量用户由 owner 线下引导重置（`onboard --backend ladybug`）。不做 GML→lbdb 转换，不加专门错误指引。

**验收**：全仓无 networkx 后端引用（visualizer 除外）；测试全绿（Ladybug 后端）；breaking 清单进 release notes；specs 同步（graph/config/cli/data-model/AGENTS 树/specs README）。

---

## A3 graphmodel.py 单一 schema 源

**范围**（讨论稿 A.2-1）：元模型单点声明 = 6 节点 9 边的类型/属性/类型/业务键 + CSV 表头格式 + 必填校验 + 增量分类键（与 A5 共用 A.3 表）。由此**生成/驱动**：

1. CSV 序列化/反序列化（一个解析器替代 2 份表头容错：falkordb_loader / ladybug_loader）
2. 导入校验规则（`import_report.run_validation_checks` 的 duplicate/missing/orphan 改由元模型数据驱动）
3. `write_node_csv` / `node_id.NODE_PREFIXES` 的表头与前缀从元模型取（`node_id` 生成逻辑不动）
4. `data-model.md` 生成（**已拍板**）：生成物**入仓** + CI 防漂移校验（`--check` 模式 diff 即红）

**验收**：元模型为唯一定义点（新增属性只改一处即全链路生效）；迁移前后 CSV 产物逐字节一致（golden）；现有 import_report 用例全绿。
**明确不做**：AGENTS.md 注释生成（**已拍板不做**）；节点/边类型本身的增删。

---

## A4 MetadataRepository + ChangeSet（仓储化）

**范围**（讨论稿 A.2-2 / A.4）：以嵌入式数据库为载体的元数据仓储，CSV 降为导出格式。

**落位与载体（已拍板）**：位置 `~/.govio/`（与 `config.yaml` 同级，全局单份）。载体二选一，两者均获批，实现时择一：
- **SQLite**（推荐：stdlib `sqlite3` 零新依赖、WAL 并发读、无外部锁问题）
- **DuckDB**（既有依赖；DataFrame 互操作更顺手）
文件名随载体：`~/.govio/meta.sqlite3` 或 `~/.govio/meta.duckdb`。仓储按数据源全限定标识天然隔离；多项目共用仓储时按 datasource 命名空间区分；仓储丢失可由 `--output` CSV 或源重放重建（非唯一真源）。

- 接口：`apply(ChangeSet)` / `snapshot()` / `diff()` / `export_csv(dir)`
- ChangeSet 一等公民：`added/updated/skipped/deleted` 四分类（`merge.py` 的 `classify_rows` 逻辑收编），`import-delta.json` 机制退役
- 迁移路径（A.4 四步，strangler fig）：影子落地（step 写 CSV 同时写仓储）→ import-report 改读仓储 → loader 改消费 ChangeSet → `merge.py` 删除
- `meta graph` 语义：仍以导出 CSV 供各 loader（falkordb-bulk-loader 需要文件），但 CSV 来源从"目录 merge 状态"变为"仓储 `export_csv` 产物"

**兼容性硬约束**：`import-report.json` 的 `changes` 口径、`import_counts`、三项校验字段逐字节兼容；`meta` 各子命令 CLI 契约零变化。

**验收**：501+ 测试全绿（含 `test_meta_idempotent` 幂等回归）；`merge.py` 删除后重复导入第二轮 changes 全 skipped 仍成立；CSV 产物 golden 一致。

---

## A5 摄取波次与分类增量

**范围**（讨论稿 A.3）：

- **Wave 1–4 依赖强制**：引用完整性升为仓储层校验（Wave 1 原子批次：Datasource/PT/Col/OWNS/HAS_COLUMN；Wave 2 Standard 独立；Wave 3 COMPLIES_WITH 依赖 Col；Wave 4 RELATES_TO/指标依赖 PT/Col）——CLI 推荐顺序不变，只是校验从文档纪律变内核强制
- **分类 diff 键**（A.3 表）：Wave1 按 datasource_name/full_table_name/column 快照 diff；Standard 按 standard_id 属性 diff（容忍 pivot 动态列漂移）；COMPLIES_WITH 按 (column, standard_id)；RELATES_TO 按 (source, target, relationship_type)；Metric 按 code + version/effective_from
- **删除语义二分**：源侧事实（表/列/标准）产生 `deleted` 分类；治理决策（贯标/关系/指标）永不自动删

**deleted 处置语义（已拍板：A）**：`deleted` **仅进口径报告**（import-report `changes` 增加 deleted 计数），图中幽灵节点留待 `--mode rebuild` 清理；`--mode update` 不做物理删、不做墓碑（图侧墓碑建模在 backlog B6）。

**验收**：Wave 违规输入（如先 metric 后 meta）报可读错误；同一批次 Wave1 部分失败不落半态（原子）；deleted 计数有测试用例。

---

## A6 B′ 三处重复收敛

**范围**（讨论稿 B.0）——最小、最明确：

1. **表达式归一单点**：`caliber._canonical_expr` 与 `sql_builder._resolve_formula` 的重复归一逻辑合一为共享 helper（落位受 A1 import-linter 规则约束），两处调用
2. **约束单点**：`sql_builder._check_report_ym_required` 的 report_ym 规则提为共享常量/声明（caliber 的 time_scope 期望读同一常量）
3. **type 词汇归一**：`MetricInfo.type`（`"原子"/"派生"`）与 `metric_schema.json`（`"atomic"/"derived"`）在 parse 层互相接受、内部统一（**对外契约不变**：query.json 仍接受中文值）

**验收**：golden SQL 逐字节锁定（重构前后 `build_metric_sql` 输出一致）；caliber 现有用例（`test_caliber_*`）全绿零改动；净代码行数为负。
**明确不做**：MetricIR/QueryPlan/MetricResolver/AST 化（backlog B6）。

---

## A7 行为纠正：meta recommend 不直写定稿边

**范围**：`data_standard_recommend`（recommend_entry.py）停止直写 `COMPLIES_WITH.csv`，改为落**初稿文件** `recommendations_<schema>.csv`（恢复注释掉的 `_recommendations_confirm` 意图）；stdout 提示语同步（告知初稿位置与定稿方式）。

**定稿通道（已拍板）**：**零新命令**——人审初稿后手工整理为 `COMPLIES_WITH.csv` 落 `--output`，走既有 `meta graph` 导入。`meta review`/candidates 机制在 backlog B6。`--apply-directly` 逃生阀**不保留**（随 A2 合并一次 breaking 发版）。

**兼容性**：行为 breaking，随 0.9.0 发版（见决策记录 D1）。

**验收**：`meta recommend` 产物为初稿 CSV + 提示语；skills/govio-meta 流程说明同步（推荐→人审→COMPLIES_WITH→meta graph）；metadata.md / cli.md 同步。

---

## 跨任务决策记录（2026-12-07 owner 拍板）

| # | 决策 |
|---|---|
| D1（原 TBD 1） | **是**：A2 + A7 两个 breaking 攒一次 0.9.0 发版（版本号统一升版 + release notes + owner 手工发 GitHub Release/PyPI per release.md） |
| D2（原 TBD 2） | 存量 `graph.networkx` 配置**实现上不做支持**：自然落到既有校验报错，用户重置由 owner 线下引导 |
| D3（原 TBD 3） | 仓储落位 **`~/.govio/`**（与 config.yaml 同级）；载体 **SQLite 或 DuckDB 均可**（推荐 SQLite：stdlib 零新依赖、WAL）；`--output` CSV 继续作为对外交付物 |
| D4（原 TBD 4） | **可以**：`data-model.md` 生成物入仓 + CI 防漂移校验；AGENTS.md 注释生成不做 |
| D5（原 TBD 5） | **A**：deleted 仅进口径报告，图中幽灵节点留待 rebuild 清理 |
| D6（原 TBD 6） | **可以**：A7 定稿通道零新命令；A1 契约测试以 skills JSON 文档 + regression 快照为基准做 golden files |
| D7（原 TBD 7） | **可以**：import-linter 进 dev 依赖 + `[tool.importlinter]` 配置（提交前按双源策略刷新 uv.lock） |
