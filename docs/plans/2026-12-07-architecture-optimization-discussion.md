# Govio 架构优化讨论稿（暂存）

> **状态**：讨论稿 / 暂存，未进入实施排期。
> **日期**：2026-12-07
> **范围**：两个架构优化精简方向的设计讨论 + 领域专家视角的额外建议 + 讨论中形成的语义澄清与决策。
> **性质**：本文是设计讨论记录，不是 spec；实施前需按 `AGENTS.md` 文档同步规则更新对应 spec。
> **范围纪律（2026-12-07 定）**：本轮架构讨论的目的是**精简现有实现**（删重复、收边界、降复杂度），不是功能路线图。凡属"新增能力"的机制设计（即便合理）均移出实施范围，降为 backlog 选项；方向 B 的机制设计（MetricIR/QueryPlan/delta 物化/审定工作流机制等）已按此移出，仅保留 B′「三处重复收敛」与 A7 的行为纠正。

---

## 0. 问题诊断：三堵"承重墙"与一个空白

（以下事实均已在 0.8.2 代码中核实）

| 承重墙 | 代码证据 | 代价 |
|---|---|---|
| **① CSV 即内部协议** | 管线是 `step_*_export` 写 CSV → `merge.py` 按业务键合并 + `import-delta.json` → 三个 loader 各自解析同一套 CSV（表头容错逻辑写了 3 遍）→ `graph_ops` → assets | 文件系统成了模块间 API；schema 变更要动 5+ 处；测试靠真实文件 |
| **② 领域规则寄居在 CLI** | node_id 赋值在 `steps.py`、增量分类在 `merge.py`、孤儿边校验在 `import_report.py`、空结果守卫在 `commands.py`——全是领域能力，却住在 `cli/` | CLI 层 2000+ 行；领域逻辑无法被库调用方复用；大量测试在测 CLI 编排而不是领域 |
| **③ 三个 SQL 子系统互不共享模型** | `sql_builder`（JSON→SQL）、`caliber.py`（SQL→事实→比对）、loader 类型系统——caliber 的 `_canonical_expr` 与 sql_builder 生成端毫无共享；`sql build` 的指标是 query.json 手工重描述（`type: "原子"/"派生"`），与 `metric_schema.json`（`"atomic"/"derived"`）是两套词汇；`sql caliber -m` 会从图谱解析指标引用而 `sql build` 不会 | 口径比对只能靠字符串/中文语义提示（spec 里"证据强度=弱"的条目根因在此） |

**空白：元数据没有生命周期。** `classify_rows` 只有 added/updated/skipped——源库删表/删列后，图里永远留着幽灵节点。"这个字段去哪了"无法回答。

**CSV 协议的历史成因**（讨论中说明）：FalkorDB 基于 Redis，早期要求全局唯一数值型 ID，CSV 是"凑齐全量 → 统一导入时分配 ID"的暂存协议。node_id 改为确定性 10 位字符串 ID 后（data-model.md 明确 "not sequential integers"，falkordb_loader 已按字符串 `:ID(...)` MERGE），该约束已解除——**"凑齐所有 CSV 再导入"是纯历史遗留**，方向 A 的仓储化不破坏任何现存约束。

---

## 1. 方向 A：元数据内核（Metadata Kernel）
### 用「领域存储 + 端口适配器」替换「CSV 协议 + CLI 编排」

### A.1 目标形态

```
                    ┌────────────── ports（Protocol）──────────────┐
Source adapters     │                                             │   Sink adapters
┌─────────────┐     │  MetadataSource   GraphSink   AssetRenderer │   ┌──────────────┐
│ TDSLoader   │────▶│  (load_tables/    (apply_     (render_      │◀──│ falkordb     │
│ DuckDBLoader│     │   load_columns/    changeset/  schema/names/ │   │ ladybug      │
│ Mysql/Postg │     │   list_schemas)    clear)      metrics)     │   └──────────────┘
│ /TrinoLoader│     │                                             │
└─────────────┘     │        ┌───────────────────────┐            │
                    └───────▶│  MetadataRepository   │◀───────────┘
                             │  （元数据内核）          │
                             │  · typed nodes/edges  │
                             │  · ChangeSet 增量语义  │
                             │  · run manifest 溯源   │
                             └───────────────────────┘
```

### A.2 四个核心抽象

**1. `graphmodel.py` — 单一 schema 源（元模型）**
节点/边类型、属性、类型、业务键、CSV 表头、必填校验在一处声明式定义（今天散在 data-model.md 文本 + `node_id.NODE_PREFIXES` + `write_node_csv` 表头拼接 + `import_report.run_validation_checks` + 三个 loader 的表头容错 + AGENTS.md 树）。由此生成：
- `data-model.md`、AGENTS.md 目录注释——**文档同步规则从"人工纪律"变成"生成产物"**（AGENTS.md 那条"必须同步更新 specs"的规则是 schema 非单一源的症状）
- CSV 序列化/反序列化（一个解析器替代 3 份表头容错）
- 导入校验规则（duplicate/missing/orphan 不再是手写 if）

**2. `MetadataRepository` — 元数据仓储**
- 内部表示不再是"目录里的 CSV"，而是**带版本的 typed 表**。落盘载体建议用 **DuckDB 文件**（已是依赖）：一个文件、SQL 可查、原子、天然支持 `except`/`intersect` 做差异计算
- 对外暴露 `apply(ChangeSet)` / `snapshot()` / `diff(other)` / `export_csv(dir)`（CSV 降级为**导出格式**，仅为 falkordb-bulk-loader 等外部工具保留）
- **ChangeSet 是一等公民**：`import-delta.json`（added/updated/skipped）是雏形，补 **`deleted`（墓碑）**，`merge.py` 的分类逻辑收编为 `ChangeSet.classify()`

**3. 端口收敛**
- `MetadataSource`：6 个 loader 已 duck-type 出 `PhysicalTable`/`Col`/`load_*` 接口（`type_parser` 的三份方言实现收敛为一份是成功先例），补 `Protocol` + 共享输出校验即可
- `GraphSink`：`apply_changeset`/`full_import`/`clear`/`schema` 四个方法。**写路径也进工厂**（今天 `GraphFactory` 只管读，写路径散在 `graph_ops` + 三个 loader）；`apply_changeset` 对两后端统一 MERGE/upsert 语义（networkx 已裁，见附录）

**4. Run Manifest（溯源）**
每次导入产出 `run-manifest.json`：输入声明文件哈希、源 schema 指纹、代码版本、ChangeSet 摘要、输出快照 ID。支撑**可复现**（同输入必同图）与**漂移检测**（两次 manifest diff = "源库发生了什么"，生命周期问题的第一块拼图）。

### A.3 摄取波次与分类增量方案（讨论补充）

**摄取依赖 DAG**（领域约束，讨论确认）：

```
Wave 1（原子批次）    : Datasource + PhysicalTable + Col + OWNS + HAS_COLUMN   ← 强绑定，一次性摄取
Wave 2（独立）        : Standard                                                ← 随时可入
Wave 3（依赖 Col）    : COMPLIES_WITH（贯标）
Wave 4（依赖 PT/Col） : RELATES_TO、Metric/Dimension + 5 类指标边
```

- 与现有 CLI 推荐顺序（meta → std → compliance → rel → metric → graph）一致，但改为**内核强制**（引用完整性从各 loader 的 validate 上升为仓储层约束），不再是文档纪律
- **Wave 1 是一个 ChangeSet 原子批次**（部分应用会产生孤儿列）；多来源多次 `meta meta` = 同类别的多个快照 ChangeSet，全限定标识的 datasource 前缀保证跨源不碰撞
- B.3 的「初稿→核验→定稿」工作流位于 Wave 3/4 入口之前（核验产物才构成这两个波次的 ChangeSet）

**分类增量方案**（"更新而非重建"的落点，每类一个 diff 键和删除语义，收编进 `ChangeSet.classify()` 的分类参数）：

| 类别 | 来源 | 波次 | 业务键 | 增量判定 | 删除语义 |
|---|---|---|---|---|---|
| Datasource/PT/Col/OWNS/HAS_COLUMN | TDS/数据源抽取 | Wave 1（原子） | datasource_name / full_table_name / column | 源快照 diff（属性逐列比对） | 源库删表/列 → 墓碑 + **级联影响报告**（下挂贯标/关系/指标引用告警，不自动删治理事实） |
| Standard | TDS 治理库 | Wave 2 | standard_id | 属性变化（含 pivot 动态列，需容忍属性 schema 漂移） | 废止走 SUPERSEDES/墓碑 |
| COMPLIES_WITH | 核验后初稿 / TDS 合规导出 | Wave 3 | (column, standard_id) | 边存在性 + 属性 | **解除贯标是治理决策，永不自动** |
| RELATES_TO | 核验后初稿（关系 JSON） | Wave 4 | (source, target, relationship_type) | 端点 + 属性 | 撤销是治理决策 |
| Metric/Dimension + 5 边 | 指标 JSON | Wave 4 | code | 定义版本（version/effective_from，SUPERSEDES） | 下线走 SUPERSEDES/墓碑 |

- 级联影响报告 = import_report 三项校验（orphan_edges）的主动化：删列时提前回答"哪些贯标/关系/指标引用了它"
- 删除语义分两类：**源侧事实**（表/列/标准）随快照 diff 产生墓碑；**治理决策**（贯标/关系/指标）的撤销只能由人做出——与 B.3「初稿→核验→定稿」同一原则

### A.4 迁移路径（strangler fig，CLI 契约零变化）

1. 立 `graphmodel.py`，`write_node_csv`/`import_report`/loader 改为从它生成（行为不变，501 测试即回归网）
2. `MetadataRepository` 以"CSV 目录的影子"落地：`step_*_export` 写 CSV 同时写仓储，`import-report` 改从仓储读（`changes` 字段口径不变）
3. loader 改为消费 ChangeSet；`merge.py` 删除
4. CLI 缩为：argparse + 退出码 + 输出格式（预计 `cli/meta/` 从 2000+ 行降到 ~600 行）

**量化收益**：净删约 3 个重复解析器 + 2 个分类器；新增数据源 = 1 个 adapter（~150 行）；新增图后端 = 1 个 sink；AGENTS.md/spec 同步负担消除一半以上。

---

## 2. 方向 B：语义内核 + 增量物化（Incremental Semantic Layer）

> **⚠ 范式修正（2026-12-07）**：本节大部分为**新增能力设计**（MetricIR/QueryPlan 分层、MetricResolver、delta 物化、meta review 机制、信任信号增强），违背"精简现有实现"的讨论目的，**已移出实施范围**（下文保留为记录与 backlog 选项）。精简范式下方向 B 收缩为 **B′：三处重复收敛**（见 B.0），与 `type_parser` 收敛同性质；另保留 A7 中的**行为纠正**（`meta recommend` 不直写定稿边）。

### B.0 B′：三处重复收敛（精简后的全部实施内容）

1. **表达式归一单点**：`caliber._canonical_expr` 与 `sql_builder._resolve_formula` 的重复逻辑合一（一个共享 helper，两处调用）
2. **约束单点**：`report_ym` 强制过滤规则从 `sql_builder._check_report_ym_required` 硬编码提为共享常量/声明（两处推断变一处）
3. **type 词汇归一**：`MetricInfo.type`（`"原子"/"派生"`）与 `metric_schema.json`（`"atomic"/"derived"`）两套词汇在 parse 层统一

净效果：删重复代码、消词汇分裂，**零新概念、零新契约面**。以下 B.1–B.5 机制设计仅作记录，不进入实施。

### B.1 动机

`caliber.py` 的判定纪律（宁 unknown 不误报）是对的，但 spec 自己承认大量证据是"弱证据/存疑"——根因是拿 sqlparse 词法事实去和 JSON 定义文本做字符串级比对。而 `sql_builder` 手里有结构化指标定义却不给它用。**生成和校验是同一模型的正逆运算，今天各建各的。**

### B.2 Metric IR（语义内核）——分层设计（含讨论修正）

**消费者定位（讨论确认）**：方向 B 服务于**外部 Agent（pi / Claude Code / Codex）的可信取数管道**，是其信任基座：

```
govio-cli query          govio-cli sql build         govio-cli observe load      govio-cli sql caliber
元数据发现（表/字段/      JSON 规格 → 组装 SQL          执行 SQL → DataFrame         口径核验 → 可信度
关联/指标，图谱只读）      （QueryPlan IR → SQL）        （sql_guard 只读防护）        （SQL → IR → 比对定义）
```

`sql build` 是 IR→SQL（生成方向），`caliber` 是 SQL→IR（解析方向）——MetricIR 的解析/归一质量直接决定 Agent 拿到的可信度信号质量。核验对象可能是组装 SQL，也可能是用户直接输入的 SQL。

**契约冻结点**：该管道上有 4 个 Agent API 契约——query.json 输入格式（govio-query skill 定义）、sql build 输出、caliber JSON 输出（`status`/`differences` 形状）、observe load JSON 输出。MetricIR 是内部实现细节可重构，这 4 个形状是外部 Agent 提示词的一部分，B1/B2 重构以它们不变（或 additive）为前提（A1 contract test 的结构性需求）。

**术语区分**：B.3 的「初稿→核验→定稿」核验 = **治理事实的人工审定**（下文称"初稿审定"）；caliber 口径核验 = **SQL 可信度的机器评估**。两者机制无关，勿混。

**术语**：IR = Intermediate Representation（编译器术语"中间表示"，非 Information Retrieval）。类比：源语言（指标 JSON/手写 SQL）→ 统一 IR → 目标代码（各方言 SQL）；口径比对 = 两个 IR 的树差分。如觉 "IR" 易误读，可改叫**"指标语义模型"（Metric Semantic Model）**——dbt MetricFlow / Airbnb Minerva 的措辞。

**关键设计约束（讨论中确认）**：`build_metric_sql` 会接到**超出元数据范围**的 SQL 构建，因此 IR 必须**分两层**，不做大一统：

```
query.json ──parse──▶ QueryPlan（请求 IR：引用 + 绑定）        ← 执行上下文域
                        │  filter 值、order、limit、cte_refs 都是 binding
                        ▼
              resolve（经 MetricResolver）
                        │
              MetricDef IR（语义内核）◀── 图谱/MetricLoader（权威源）← 元数据域
                        │
                        ▼
              validate（report_ym 等约束来自语义内核）
                        │
                        ▼
              compile ──▶ 目标方言 SQL（DuckDB/MySQL/Postgres/Trino）
```

| 域 | 输入项 | 归属 |
|---|---|---|
| 元数据域（治理声明） | code/type/source_table/formula/actual_column/time_column | 语义内核，来自图谱/MetricLoader，版本化可校验 |
| 执行上下文域 | `cte_refs`（observe DataFrame 绑定 SQL）、filters **值**、order_by、limit、临时 dimensions | QueryPlan 绑定层，**不进语义内核** |

四条边界纪律：

1. 语义内核只装图谱知道的东西（指标/维度定义、表达式 AST、约束）
2. `cte_refs` 是不透明绑定（`名称 → SQL/表名`），只作额外 FROM 项——与 config.md"图上只保存治理侧的事实"同一条纪律
3. **filters 拆两半**：键 → 解析成列/维度引用（进 IR，caliber 的 filter 维度靠它）；值 → 字面量留请求层
4. 未声明的临时维度不禁止、标记 `unresolved`，caliber 据此诚实地降级证据强度

**编译目标澄清**：语义内核的目标是**关系型 SQL**（指标问数，面向 DuckDB/MySQL/Postgres/Trino）；Cypher/Ladybug 方言是另一个编译目标（图查询视图）。两者共享词汇表但**不共用一个 IR**，是方向 B 里两个独立后端。

**核验的自包含原则（讨论修正）**：曾考虑按来源分三档证据（组装未改动走免解析对照、组装后改动走 diff、用户 SQL 全解析），以 `sql build` sidecar（QueryPlan 摘要 + hash）为凭据。**讨论否决：不能强制执行的溯源不是证据**——sidecar 依赖 Agent 自觉携带与保留，SQL 文本才是唯一必然传递的载体。修订为：

1. **单路径核验**：`SQL 文本 → AST 归一 → MetricDef IR 比对 → 三态判定`，无状态、不区分来源、不看标记。判定语义收敛为一句话："这段 SQL 的口径与指标定义的一致性"——与来源无关
2. **证据强度的投入点从溯源记账转到解析/归一质量**：别名展开、表达式等价（`SUM(x)` vs `SUM( x )` vs `SUM(a.x)`）、方言归一——解析歧义消掉，弱证据自然变少，且不依赖任何人配合
3. **强绑定钩子放执行边界**：唯一能保证"被检 SQL = 被执行 SQL"的时刻是执行时刻。`observe load` 可选内置核验（见待决策点 12）是身份绑定的唯一可信锚点——同一进程检查同一条语句，无运输问题
4. **`sql build` 不加 sidecar**（最多调试输出，永不进信任链）；B1 少掉 plan-hash 记账，契约面维持 4 个不变

生成与核验的连接方式：`sql build` 的价值在生成侧（结构化规格→无歧义 SQL），`caliber` 的价值在核验侧（任意 SQL→可信度）；两者通过**共同的 MetricDef IR（定义侧）**连接，而非产物传递（SQL 侧）。

**可信度输出的两个候选补充（待拍板）**：① 聚合信任级——多指标 SQL 的整体信号（如 `summary: {consistent: 2, unknown: 1}`，additive）；② facts-only 模式——用户 SQL 无对应指标定义时，只报告解析事实（聚合/过滤/时间窗/引用列）不作判定，提供"SQL 实际干了什么"的可解释性。

**B0/B1/B2 支持路径**（每步独立可交付）：

| 阶段 | 内容 | 依赖 | 兼容性保障 |
|---|---|---|---|
| **B0**（纯内聚重构） | 从 `_resolve_formula` 字符串替换与 caliber `_canonical_expr` 提炼**表达式 AST**；`build_metric_sql` 内部走 AST，签名不动 | 无 | golden SQL 测试锁定输出逐字节不变 |
| **B1**（模型分层） | 拆 `MetricDef IR` + `QueryPlan`；`MetricResolver` 统一两入口：query.json 内联（向后兼容）或图谱引用（`sql build -m`，对齐 `sql caliber -m`）；`type` 归一 `原子/派生 ↔ atomic/derived` 在 parse 层消化 | 无 | query.json 契约不变 |
| **B2**（借力 A） | 权威源切到 MetadataRepository；QueryPlan 落 run manifest（"这个数字怎么算出来的"可溯源） | A 的仓储/manifest | CLI 不感知 |

**B1 红利**：`_check_report_ym_required` 今天是 sql_builder 硬编码规则（拉链表必须带 report_ym 过滤），实为**表/指标级声明约束**。建模进语义内核（如 `requires_filter: {report_ym}`）后，`build_metric_sql` 的校验和 caliber 的 time_scope 期望读同一条声明（现在各自推断）。

**遗留范围问题（待确认）**：`build_metric_sql` 将来是否会接**跨数据源联邦查询**（cte_refs 跨 datasource）？若是，QueryPlan 绑定层要带 datasource 维度，编译目标从"单引擎方言"变"联邦下推"（或走 observe `load --memory` 汇聚）。设计预留扩展点但不实现。

### B.3 「初稿 → 核验 → 定稿」工作流（讨论修订版）

> **修订记录**：初版提出"关系证据统一（消灭双源）"（`RelationshipEvidence` 并集模型，`evidence: declared|inferred`）——**讨论中确认这不是真实需求**。置信度/provenance 不得泄漏进事实层：`RELATES_TO` 一经成立就是无等级的事实，不存在"0.9 置信度的 RELATES_TO"。推测与定稿不是同一实体的两种证据强度，而是**工作流的两个阶段**。

**域语义（不变式）**：

1. **初稿是推测**：Explorer 的关系推断、Recommender 的 k-NN 推荐，产出的都是初稿——可带证据和置信度，但永远不直接进入图谱
2. **定稿是无等级的事实**：`RELATES_TO` / `COMPLIES_WITH` 一经成立，图上没有置信度、没有 status 属性、没有 evidence 字段
3. **定稿通道唯一**：核验通过的初稿，关系走 `relationship_schema.json` 形状 → `meta rel` 全链路；贯标走 `COMPLIES_WITH.csv` → 既有合并链路。**零新图模型、零新边类型**
4. **证据只活在初稿层**：值重叠率、相似度、来源数据集、产生时间——为核验服务，生命周期止于决策
5. **决策是治理事实，追加式留痕**：who / when / 初稿证据指纹 / 采纳或拒绝 / 备注

**两条链路的统一形态**：

| | 关系链路 | 贯标链路 |
|---|---|---|
| 初稿产生 | `observe explore`（infer_foreign_keys 等） | `meta recommend`（k-NN，替代直写 COMPLIES_WITH） |
| 初稿证据 | 列对、值重叠率、置信度、来源 DataFrame | 推荐 Top-N、分数、邻居列 |
| 初稿载体 | `.govio/candidates/relationships/` | `.govio/candidates/compliance/` |
| 核验动作 | `meta review`（采纳/拒绝） | 同左（同一机制，不同 lane） |
| 定稿产物 | `relationship_schema.json` 形状 JSON → `meta rel` | `COMPLIES_WITH.csv` → 既有合并链路 |
| 拒绝处理 | 进 rejected 集（抑制重复提议） | 同左 |

**确认动作接口草案**（`meta review` 子命令组，复用 meta 包分层）：

```bash
govio-cli meta review list [--lane rel|compliance] [--status pending|confirmed|rejected]
govio-cli meta review show <draft_id>                    # 单条证据详情（供人工/技能核验）
govio-cli meta review accept <draft_id>... [--note ...]  # 采纳 → 待导出
govio-cli meta review reject <draft_id>... [--note ...]  # 拒绝 → rejected 集
govio-cli meta review export [--lane rel|compliance]     # 已采纳初稿 → 定稿产物 → 走既有导入链路
```

- 输出契约沿用现有约定：结果 JSON 落 stdout（`success`/`error` 形状不变），失败 `❌` → stderr + 退出码 1；空清单 0
- **初稿 ID 用确定性哈希**（业务键 + 证据指纹）；`explore`/`recommend` 重复运行**刷新证据但不重置决策**；证据指纹变化才重新置 pending——防止"跑一次探查冲掉人核验过的结论"
- 初稿与核验**异步解耦**：explore/recommend 是批处理，review 任何时刻由任何核验人（含技能会话式人工确认）执行

**对现状代码的影响**：

| 位置 | 变更 |
|---|---|
| `recommend_entry.py` | **行为变更**：COMPLIES_WITH.csv 直写改初稿落盘（`recommendations_<schema>.csv` + 候选工作区）——注释里的 `_recommendations_confirm` 语义复活 |
| `cli/meta/parser.py` + `commands.py` | 新增 `meta review` 子命令组 |
| `observe_data/tools/` | `explore` 增加初稿输出（薄层约定不变） |
| specs 同步 | cli.md（review 子命令 + recommend 行为变更）、metadata.md（recommend_entry）、observe-data.md（explore 初稿输出）；data-model.md **不动** |
| `skills/govio-meta` | 技能流程加核验环节 |

**长期价值**：「初稿→核验→定稿」定义了 Govio 的**治理工作流内核**——任何"机器提议、人负责"的动作（口径变更提议、质量处置、指标下线提议）都走同一机制。机器的推测权和人的定稿权在架构上彻底分离。

### B.4 全链路 delta 物化

- 图同步：两后端（FalkorDB/Ladybug）统一按 ChangeSet 做 MERGE 增量（方向 A 的 `GraphSink.apply_changeset`），rebuild 只留灾难恢复；`--mode update` 对 Ladybug"缺列跳过"类补丁随之消失
- **assets 是"面向 Agent 的物化视图"**（Govio 最独特的产品概念：schema.md/names/metrics_index.md 是给 LLM 消费的 prompt-view）。按 node_id 哈希增量刷新，"每次导入后重生成 assets"零成本——agent 上下文从"上次手动重建的快照"变"与图同步的实时视图"
- Ladybug `.gen<N>` 代际指针是现成快照隔离实现，**snapshot ID** 概念上移仓储层：CSV 目录、assets、import-report 挂同一快照 ID，任意报告可复现

### B.5 生命周期与墓碑

run manifest diff（A.2 Run Manifest）+ ChangeSet.deleted = 完整元数据时间线。图上加 `valid_from/valid_to`（或 tombstone + 复用 `SUPERSEDES` 边），`meta graph` 报告增加 `deleted` 口径。**这是治理平台从"目录"升级为"账本"的分界线。**

（注：原初版 B.3 中"关系双源校验"——声明了但数据上不成立→告警——**保留**，归入数据质量监控/可观测性线，与推测/定稿边界无关。）

---

## 3. 专家圆桌：领域专家会做而我们没要求的事

| 专家（领域） | 会立刻指出的 | 该做的事 | 成本 |
|---|---|---|---|
| **Neal Ford / Rebecca Parsons**（演化式架构） | fitness functions 已存在（501 测试、退出码契约）但不成体系 | ① import-linter 进 CI（`tools→core`、`core↛cli` 今天只是约定）；② 重大决策写 ADR（CSV 协议、Ladybug CoW、exec 查询）；③ skills↔CLI JSON 输出契约做 consumer-driven contract test | 低 |
| **Chad Sanderson**（数据契约） | 3 个 JSON Schema 是契约雏形但**没有变更治理** | `meta schema` 输出做 breaking-change 检测进 CI（additive 放行/breaking 拦截，摄入前 schema diff 两级门禁——2025 业界共识） | 低 |
| **Barr Moses**（数据可观测性） | import-report 是时点校验不是监控 | 五支柱持续监控：freshness/volume/schema drift（run manifest diff 天然是它）/quality/lineage。低成本起点：manifest diff 趋势告警 | 中 |
| **Julien Le Dem**（OpenLineage） | 管线每步产生血缘却没有标准格式输出 | 每个 `step_*` 发 OpenLineage 兼容事件（run id = manifest id）；退出码 5/6 是给编排系统的接口，血缘事件是另一半 | 低-中 |
| **MetricFlow / Minerva 学派**（Tristan Handy / Airbnb Robert Chang） | 指标应"定义一次、处处消费"；口径比对应是指标定义的 CI 测试 | 方向 B 的 MetricIR；`effective_from`/`version` 已建模但无消费方——补指标变更历史查询，caliber 升级为导入门禁（`meta metric` 时自动对存量 SQL 口径回归） | 中（含在 B） |
| **Frank McSherry**（增量视图维护） | 全量重生成 O(全量)，应 delta 进 delta 出 | assets/图同步/报告按 ChangeSet 增量（B.4）；`benchmarks/` 加增量基准（delta/全量比例今天没测） | 低（度量）/中（实现） |
| **Martin Kleppmann / Pat Helland**（数据系统） | CSV 目录被原地 merge 改写违反不可变原则；重建不可复现 | run manifest + 追加式 ChangeSet 日志（import-delta.json 不清零而轮转归档）；assets/report 从 snapshot id 可复现——"元数据的可复现构建" | 中 |
| **Kent Beck**（简单性） | 先问：三个图后端都活着吗？ | 使用率驱动裁剪（**2026-12-07 已决：裁 networkx，保留 FalkorDB + Ladybug**，见附录）。"先让改变变容易（方向 A），再做容易的改变" | 低 |
| **Prukalpa Sankar / Satyen Sangani**（active metadata） | 资产和推荐都是单向输出 | **写回闭环**——与 B.3 同构：推荐初稿→人工核验→定稿写回。Atlan 2025 Context Lakehouse 方向："agents read context, write it back"。skills 架构天然适合，缺的是写回协议 | 中（含在 B.3） |
| **Jesús Barrasa**（图建模） | `reference-ladybug.md` 的"Cypher 方言坑"表是抽象缺失的气味 | **图视图 API**：skills 手写 Cypher 收编为参数化命名查询（`find_table(name)`/`metric_lineage(code)`…），后端差异在 view 层消化；顺带消灭 `cmd_networkx` 的 `exec()`——与 sql_guard 安全姿态统一 | 中 |

**圆桌共识**：方向 A/B 解决"代码重复与模型割裂"；专家清单解决"**契约、溯源、闭环**"三件没人要求的事——前两件是工程卫生，第三件（写回闭环）是产品级差异化。

---

## 4. 讨论中形成的澄清与决策记录

1. **术语澄清**：IR = Intermediate Representation（中间表示，编译器术语），非 Information Retrieval。对外行文可改称"指标语义模型（Metric Semantic Model）"。
2. **build_metric_sql 的范围超出元数据域**（讨论提出的关键问题）：其输入横跨元数据域（指标定义）与执行上下文域（cte_refs/filters 值/order/limit/临时维度），且与 metric_schema.json 存在两套词汇（`原子/派生` vs `atomic/derived`）。决策：**IR 分两层**——MetricDef IR（语义内核，只装治理事实）+ QueryPlan（请求 IR，装绑定）；cte_refs 不进语义内核；未声明维度标记 `unresolved`。B0/B1/B2 三阶段支持，B0/B1 不依赖方向 A。
3. **"关系证据统一"被否决**（讨论修正）：RELATES_TO 是**已确认的定稿**表关联；RelationExplorer 是**推断动作**，给出推测；须 human-in-the-loop 核验后才能形成 RELATES_TO。并集证据模型会让下游永远带 `WHERE status='confirmed'`，把工作流状态污染进查询语义。
4. **数据标准贯标同语义**（讨论确认）：推荐给出**初稿**，人员核验后形成**定稿**。现状 `meta recommend` k-NN 命中直写 COMPLIES_WITH.csv 是同一个缺口（`recommend_entry.py` 中被注释的 `_recommendations_confirm` 是该意图残留）。两条链路统一为「初稿→核验→定稿」工作流（见 B.3）。
5. **图上只保存定稿事实**——与 data-model.md"图上只保存治理侧的事实"、config.md"两条独立时间线"是同一纪律的三次体现。
6. **CSV 模式的历史成因与摄取依赖**（讨论补充）：CSV 是 FalkorDB 数值 ID 时代"凑齐再统一导入"的暂存协议，约束已随确定性字符串 ID 解除；数据源/表/列强绑定可一次性摄取（Wave 1 原子批次），标准独立，贯标需列就位，表关系/指标需表列已入——据此形成 A.3 的摄取波次 DAG 与分类增量方案（每类一个 diff 键与删除语义）。
7. **图库后端裁剪**（2026-12-07 决策）：**去除 networkx 后端，仅保留 FalkorDB 与 LadybugDB**。连带效应：`cmd_networkx` 的 `exec()` Python 查询面随之消失（它是 src/ 里唯一的 exec 调用点），查询面收敛为纯 Cypher——决策点 4 自然消解大半。
8. **方向 B 定位与核验自包含原则**（2026-12-07 讨论）：方向 B 是外部 Agent 可信取数管道（query → sql build → observe load → sql caliber）的信任基座；**否决 sql build sidecar 溯源**——不能强制执行的溯源不是证据，SQL 文本是唯必然传递的载体，核验必须自包含（单路径 AST 归一比对，与来源无关），强绑定钩子放执行边界；契约面（4 个 Agent API）保持不变。
7. **图库后端裁剪**（2026-12-07 决策）：**去除 networkx 后端，仅保留 FalkorDB 与 LadybugDB**。连带效应：`cmd_networkx` 的 `exec()` Python 查询面随之消失（它是 src/ 里唯一的 exec 调用点），查询面收敛为纯 Cypher——决策点 4 自然消解大半。

---

## 5. 待决策点（汇总）

| # | 决策点 | 背景 |
|---|---|---|
| 1 | ~~三个图后端的真实使用率？~~ **已决**：裁 networkx，保留 FalkorDB + Ladybug（影响清单见附录） | Kent Beck 之问 |
| 2 | 元数据生命周期（删除/墓碑/历史）是 0.9 范围还是后续？动图模型，影响迁移成本 | B.5 |
| 3 | schema 单一源生成文档：AGENTS.md 同步规则改"生成产物"路线？改变协作纪律 | A.2-1 |
| 4 | ~~`exec()` 查询面收不收敛成图视图 API？~~ 随 networkx 裁剪自然消解大半（exec 仅存于 networkx Python 查询模式）；剩余议题：纯 Cypher 查询面要不要加图视图 API 化解 Ladybug 方言坑 | 圆桌（Barrasa/安全） |
| 5 | 落地顺序：建议 A→B 串行（A 的 ChangeSet 是 B 前置）；圆桌"低成本"项（import-linter/ADR/contract test/manifest）本周可并行，是所有重构的安全网 | 总体 |
| 6 | `build_metric_sql` 是否要接跨数据源联邦查询？决定 QueryPlan 绑定模型留不留 datasource 路由位 | B.2 遗留 |
| 7 | `meta recommend` 的 breaking 策略：0.9 带 `--apply-directly` 逃生阀 + deprecated，还是直接切初稿模式？ | B.3 |
| 8 | 核验的交互形态：CLI 清单式（`review list/accept`）为主还是技能会话式为主？接口两者支持，0.9 先做一条腿 | B.3 |
| 9 | 删除级联处置策略：墓碑 + 级联影响告警（不自动删治理事实）还是自动级联失效（如指标引用被删列时自动标失效）？ | A.3 分类增量 |
| 10 | ~~caliber 聚合信任级~~ **移出范围**（新增能力，backlog） | ~~B.2 可信度输出~~ |
| 11 | ~~facts-only 模式~~ **移出范围**（新增能力，backlog） | ~~B.2 可信度输出~~ |
| 12 | ~~observe load 内置核验门禁~~ **移出范围**（新增能力，backlog） | ~~B.2 自包含原则~~ |

## 6. 下一步

- [ ] 决策点 1–5 拍板后，把方向 A（或 B0/B1）展开成可执行分阶段实施计划（含每阶段测试策略与 CLI 兼容性保障）
- [ ] 圆桌低成本项（import-linter / ADR 模板 / contract test / manifest）可先行立项，不依赖方向拍板
- [ ] 本讨论稿如进入实施，按 AGENTS.md 文档同步规则更新 cli.md / metadata.md / observe-data.md / core.md / graph.md

---

## 7. 附录：networkx 裁剪影响清单（2026-12-07 决策）

**决策**：图库类型去除 networkx，仅保留 FalkorDB（服务端）与 LadybugDB（嵌入式）——两个后端正好对应两种部署形态，且都走 Cypher 查询面。

**删除**：

| 目标 | 说明 |
|---|---|
| `graph/networkx_graph.py`、`graph/networkx_loader.py` | 后端与 CSV→GML 装载器（含 incremental GML 合并） |
| `skills/govio-query/reference-networkx.md` | 对应参考文档 |
| data-model.md「Graph Output」GML 小节 | GML 产物契约随之废弃 |

**修改**：

| 目标 | 变更 |
|---|---|
| `core/graph_factory.py` | 删 networkx 分支（剩两分支，读写路径可一并收编进方向 A 的 GraphSink） |
| `core/assets_generator.py` | 删 NetworkX 名称生成分支（names/node_names.md JSON Lines 格式） |
| `cli/query.py` | 删 `cmd_networkx`——**src/ 唯一的 `exec()` 调用点消失**，查询面收敛纯 Cypher；退出码契约中 Python exec 相关行删除 |
| `cli/onboard.py` / `cli/main.py` | `--backend networkx`、`--gml-path` 标志、交互选项删除（**CLI 契约 breaking**） |
| `cli/config.py` | 删 `graph.networkx.gml_path` 校验；存量 networkx 配置无法自动迁移，需明确报错引导重建 |
| `cli/meta/graph_ops.py` | 删 networkx update/clear/delete 路径 |
| `metadata/caliber.py` | 删 `read_metric_caliber` 的 NetworkXGraph `.G` 分支（只剩 `.query` 路径） |
| `src/govio/__init__.py` / `graph/__init__.py` | 删 `NetworkXGraph` 导出（公开 API breaking） |
| `skills/govio/SKILL.md`、`skills/govio-query/SKILL.md` | 路由与查询说明去 networkx / Python 查询模式 |
| specs | graph.md、config.md、cli.md、data-model.md、AGENTS.md 树、specs/README |

**保留但需注意**：

- **networkx 库依赖保留**：`observe_data/core/visualizer.py`（RelationVisualizer.to_networkx）仍用 `nx.DiGraph`，`pyproject.toml` 依赖不减（除非另决重写 visualizer）
- **测试迁移是主要成本**：15+ 测试文件（含 `tests/regression/`）以 networkx/GML 作为零依赖测试后端，需迁到 Ladybug（嵌入式，同样零服务依赖，天然的开发/测试默认后端）
- **两后端分工**：LadybugDB = 本地嵌入式（开发/测试/单机），FalkorDB = 服务端（团队/生产）；GraphSink 抽象只需两个适配器
