# Q2 meta graph 导入报告口径诚实化 + `--only` 边表增量 — progress.md

## 目标

让 `import-report.json` 的三类计数各说各的话、谁也误导不了谁：

- **不再出现「added 0 / skipped 3 但边其实已写入」**——`skipped` 是仓储业务键口径，
  本轮到底写没写图由新字段 `applied` 回答；
- **不再出现「报告写 added:3 但图里根本没有该边类型」**——新字段 `graph_state`
  是写图后对后端的实测计数，能直接回答「图里有没有这类边」；
- 给「只刷一张表/一类边」提供轻量入口 `meta graph --only RELATES_TO`，
  不必为 3 条边重导 13 表/116 列/6 指标。

依据：`docs/task-plan.json` round11 → Q2（含 owner 2026-12-26 拍板的
「`--only` 端点缺失硬报错、图零改动、不做隐式依赖展开」），以及父代理定稿的
R1–R6 实现口径（本轮不再改口径）。

## 取证（改前行为）

2026-12-26 govio-map 会话：`govio-map/data/meta` 是 4 数据源/13 表/116 列/6 指标的共享
CSV 目录，图却是更早重建的 4 表状态；旧 `import-report.json` 写 `mode=rebuild` 且
`RELATES_TO added:3`，但图里根本没有 `RELATES_TO` 边类型（Binder: Table RELATES_TO
does not exist）→ agent 4 次查询对账；随后 `meta graph --mode update` 为 3 条边重导全量，
报告 `changes` 显示 `added 0 / skipped 3`（边实际已写入）→ agent 又 2 次查询才敢确认。

根因：`changes` 取自 `MetadataRepository.peek_changes/take_changes` 的**本仓储会话增量**
（与图内实际状态无关，且条目的 added/skipped 只由业务键分类决定），报告里没有任何字段
描述「本次交给 loader 多少行」和「图里现在有多少」。

## 改动清单

| 文件 | 改动 |
|---|---|
| `src/govio/metadata/import_report.py` | `REPORT_VERSION` 1→2；新增 `collect_applied_counts(frames, only)`（本次交给 loader 的行数，`--only` 时只统计所选实体）；`build_import_report` 新增 `applied` / `applied_reason` / `graph_state` 三段与 `summary.applied_totals`；`backend=none` 时 `applied=null` + `APPLIED_REASON_NO_BACKEND`；没传 `graph_state` 时置 `available=false` + `GRAPH_STATE_REASON_NOT_QUERIED`（不伪造计数）；旧字段 `import_counts`/`changes`/`checks`/`summary.status` 全部保留 |
| `src/govio/metadata/repository.py` | `peek_changes(entities=None)` / `take_changes(entities=None)` / `_collect_changes(rows, entities)` 增加实体过滤：`--only` 只订阅所选实体，未选中实体的会话增量**不被取走**，留给下一次完整报告 |
| `src/govio/graph/graph_state.py`（新增） | 只读探测单点：`ladybug_graph_state` / `falkordb_graph_state`（按 graphmodel 实体标签计数，缺失类型计 0；失败 → `available=false` + `reason`，不抛）+ `ladybug_node_ids` / `falkordb_node_ids`（端点存在性，按标签分批 ≤500） |
| `src/govio/graph/ladybug_loader.py` | `upsert_csv_to_ladybug(..., only_entities=None)`：未选中实体不读不写（`None` = 既有全量行为逐字节不变） |
| `src/govio/graph/falkordb_loader.py` | `upsert_csv_to_falkordb(..., only_entities=None)` 同上 |
| `src/govio/cli/meta/parser.py` | `meta graph` 新增 `--only`（`action="append"`，`ENTITY[,ENTITY]`）；`import-schema` 不加（全量语义入口） |
| `src/govio/cli/meta/commands.py` | 新增 `_only_entities()`（逗号分隔 + 重复累加 + 去重保序，未知实体/互斥校验 → stderr + 退出码 1）；`cmd_graph` 透传 `only`/`report_state`，`--only` 下跳过 `_generate_assets` 并打印提示；`cmd_import_schema` 同样回填 `graph_state` |
| `src/govio/cli/meta/graph_ops.py` | `_update_graph(..., only=None, report_state=None)`：端点门（`_verify_only_endpoints`/`_check_only_endpoints`）先于 `materialize_new_gen`/upsert；Ladybug 在 `switch_generation` 之后、**锁内**用新代路径采 `graph_state`，FalkorDB 导入后采集；`_write_import_report(..., only=None, graph_state=None)` 透传 `peek_changes(only)`/`take_changes(only)` |
| `tests/test_import_report.py` | 既有组装用例按 `report_version=2` 与新字段加强断言（原断言未削弱）；新增 applied 全量/`--only` 收窄、`backend=none` null+reason、graph_state 回填、真实 ladybug 计数（缺失类型计 0）、库文件缺失 → `available=false` 不抛 |
| `tests/test_meta_graph_only.py`（新增） | 真实 duckdb→CSV→ladybug 夹具：①`--only RELATES_TO` 边 0→3 且其余计数不变、applied 只含 RELATES_TO、changes 只订阅 RELATES_TO、assets 逐字节不变 + 提示；②重跑幂等 applied 3 / changes skipped 3 / graph_state 不变；③端点缺失 → 报错 + `CURRENT` 指针不变 + 实测计数不变 + 报告未重写 + 退出码 1；④互斥 rebuild/clear、未知实体列可用清单、重复旗标累加；⑤`backend=none` 时 applied null + reason、端点校验回退 output CSV；⑥不带 `--only` 全量路径 assets 照常、applied 与 `import_counts` 同源 |
| `tests/test_import_schema_dispatch.py` | 打桩 `_update_graph`/`_write_import_report` 接受新增关键字（`report_state` / `**kwargs`），透传断言原样保留 |
| `docs/specs/cli.md` | `meta graph` 参数表 + 新增「`--only`（部分实体增量刷写）」小节（取值全集、与 rebuild/clear 互斥、端点完整性、assets 跳过、报告范围）；「校验报告」字段表重写（`report_version=2`、`applied`/`applied_reason`/`graph_state`/`summary.applied_totals`）+ 三段计数口径与「`changes.skipped` ≠ 未写入图」的显式口径；`peek_changes/take_changes(entities)` |
| `docs/specs/graph.md` | loader 签名补 `only_entities`；新增「部分实体增量（`meta graph --only`）」与「图状态实测计数（import-report `graph_state`）」两节：端点门查现图/CSV 回退、批量 ≤500、Ladybug `SHOW_TABLES` 前置避免 Binder 误判、FalkorDB `:ID(<Label>)` 属性口径、锁内新代计数与降级语义 |

## 报告口径（实现后）

| 字段 | 语义 | `--only` | `backend=none` |
|---|---|---|---|
| `import_counts` | CSV 目录现状行数（全量） | 不变（仍全量） | 不变 |
| `applied` | 本次交给图 loader 的行数（按实体 + `totals` + `mode`） | 只含所选实体 | `null` + `applied_reason` |
| `graph_state` | 写图后实测计数（按实体 + `available`/`reason`/`queried_at`） | 全量计数（供对账） | `available=false` + reason |
| `changes` | 仓储视角本会话增量 | 只订阅所选实体 | 同左 |
| `summary` | `changes_totals` + `applied_totals` | 同上 | `applied_totals=null` |

三段本该不相等（`import_counts` 是 CSV、`applied` 是喂给 loader 的行、`graph_state` 是图里对象）；
报告不再让读者用一段去猜另一段。

## 实现方裁决记录（父代理口径之内的取舍，均记录原因）

1. **R6「只把所选实体交给 repo.diff/apply」**：`_write_import_report` 走的 `adopt_csv_dir`
   本来就不记录增量（不调用 `diff`/`apply`），所以 `graph_ops` 不需要改造成「部分 adopt」；
   真正的风险是 `peek/take_changes` 会读到**其它步骤在同一会话留下的全量增量**。故 R6 落在
   仓储侧：`peek_changes(entities)` / `take_changes(entities)` 只订阅所选实体，
   未选中实体的增量**不取走**（下次完整报告仍可见），实现「其余不订阅」且不吞计数。
   不把 `adopt_csv_dir` 收窄到所选实体：那样 `snapshot()` 只剩所选实体，
   `checks.orphan_edges` 会把「节点帧缺失」误报成孤儿边、`import_counts` 也会失真，
   反而制造新的误导（用例已锁 `changes` 只含 RELATES_TO、`import_counts` 仍全量）。
2. **端点门放在写锁内、`materialize_new_gen` 之前**：保证「校验不过 → 不推进代际、不切
   `CURRENT`、图文件一字未动」（e2e 用 `CURRENT` 指针与实测计数双证）。
3. **Ladybug 计数用聚合语句**（`label(n)` / `label(r)`，2 次往返）而不是逐标签
   `MATCH (n:<Label>) RETURN count(n)`：后者对图中不存在的标签会抛 Binder
   `Table ... does not exist`，会把「这类边不存在（=0）」误判成「查不了」。
   FalkorDB 是 schema-less（未知标签匹配为空集），逐类型计数安全且不依赖未验证的函数。
4. **`--only` 不改 `import-schema`**：R3 只要求 `meta graph`，`import-schema` 是一步式全量入口，
   加部分刷写会与它的语义冲突（未列入本任务范围）。

## 端到端真跑（本地 `data/chocolate.db` + `data/chocolate_*.json`，临时 HOME + 临时 ladybug 后端）

夹具：`USERPROFILE/HOME` 指向 `%TEMP%/q2e2e/home`（`~/.govio/config.yaml` 指向
`%TEMP%/q2e2e/assets/ontology.lbdb`），CSV 落 `%TEMP%/q2e2e/out`，全程走真实 CLI。

① `meta meta`（4 表/17 列）→ 全量 `meta graph` → `meta rel` → `meta graph --only RELATES_TO`：

```
  RELATES_TO.csv: 3 行 -> RELATES_TO
✓ Ladybug 数据已更新
提示: --only 只刷新所选实体，未重新生成 assets；需要最新 assets 时请不带 --only 跑一次完整 meta graph
✓ 校验报告已写入: .../out/import-report.json（校验结果: pass）

before RELATES_TO = 0 | after RELATES_TO = 3
nodes 不变: True {'PhysicalTable': 4, 'Col': 17, 'Datasource': 1, 'Standard': 0, 'Metric': 0, 'Dimension': 0}
其它边不变: True
applied: {"mode": "update", "nodes": {}, "edges": {"RELATES_TO": 3}, "totals": 3}
summary.applied_totals: 3
changes: {"nodes": {}, "edges": {"RELATES_TO": {"added": 3, ...}}, "totals": {"added": 3, ...}}
```
assets 未重生成：`schema.md` mtime 停在上一轮全量的 22:22:51，两次 `--only` 后不变。

② 重跑（`meta rel` + `meta graph --only RELATES_TO`）幂等：

```
run2 applied: {"mode": "update", "nodes": {}, "edges": {"RELATES_TO": 3}, "totals": 3}
run2 changes.totals: {"added": 0, "updated": 0, "skipped": 3, "deleted": 0}
run2 graph_state 与 run1 相同: True
run2 RELATES_TO 边计数: 3
run2 summary: {"status": "pass", ..., "changes_totals": {...skipped 3...}, "applied_totals": 3}
```
（`skipped 3` 与 `applied 3` / `graph_state 3` 并列，读者不必再猜「到底写没写」。）

③ 端点缺失负例（`RELATES_TO.csv` 端点改成 `PTdeadbeef`）：

```
❌ --only 端点校验失败：1 个端点 node_id 在现图中不存在（示例: PhysicalTable: PTdeadbeef）；
   图未做任何改动。请先不带 --only 跑一次全量 meta graph 把这些节点写入后重试
❌ graph 更新失败（未生成校验报告）
exit code = 1
```
图零改动：`CURRENT` 仍为 `ontology.lbdb.gen3`、assets 下没有新代文件、
实测计数 `RELATES_TO=3 / HAS_COLUMN=17 / PhysicalTable=4` 不变、`out_bad/import-report.json`
与失败前 md5 完全一致（`8b0d3a3b...`，未写半截报告）。

④ 不带 `--only` 全量（`meta metric` + `meta graph`）照旧：旧字段全在、assets 重新生成：

```
顶层字段: ['report_version', 'generated_at', 'csv_dir', 'mode', 'backend', 'import_counts',
           'applied', 'applied_reason', 'graph_state', 'changes', 'checks', 'summary']
applied.totals: 105（12 个实体）
graph_state.edges: {"HAS_COLUMN": 17, "OWNS": 4, "COMPLIES_WITH": 0, "RELATES_TO": 3,
                    "USES_TABLE": 4, "REFERS_COLUMN": 19, "DERIVED_FROM": 4,
                    "DIMENSION_USED": 21, "SUPERSEDES": 0}
graph_state.nodes: {"PhysicalTable": 4, "Col": 17, "Datasource": 1, "Standard": 0,
                    "Metric": 6, "Dimension": 5}
changes.totals: {"added": 59, ...}   # 只有本轮新增的 metric 实体
summary: {"status": "pass", ..., "changes_totals": {...}, "applied_totals": 105}
✓ Assets 已生成到: .../assets
```

CLI 级校验（真实退出码）：`--mode rebuild --only RELATES_TO` → `❌ --only 与 --mode rebuild 互斥…`
exit 1；`--only RELATES_TO,NOPE` → `❌ 未知实体: NOPE；可用实体: …` exit 1；
`--only RELATES_TO --only Dimension` → 只刷两类实体、exit 0。

## 门禁

- `uv run --no-sync ruff check .` → All checks passed
- `uv run --no-sync ruff format --check .` → 141 → **142** files already formatted（新增 `tests/test_graph_state.py`）
- `uv run --no-sync lint-imports` → **5 kept, 0 broken**
- `uv run --no-sync python -m pytest tests/` → **984 → 991 passed, 37 skipped**（+7：`tests/test_meta_graph_only.py` +2、`tests/test_graph_state.py` +5）

## 评审处置（round11 Q2 评审 8 项，父代理裁决逐条落实）

| 项 | 级别 | 处置 |
|---|---|---|
| P1 `applied` 取数源错误 | **必修** | `applied` 改由**本轮实际交给 loader 的 `--output` 目录**现读现算：新增 `import_report.read_applied_frames(csv_dir)`（用 `graphmodel` 的 `node_csv_files()` / `edge_csv_files()` 逐文件按 loader 同口径解析），`build_import_report` 的 `applied` 缺省分支从 `frames`（仓储快照）改为 `read_applied_frames(csv_dir)`，`--only` 照旧收窄；`import_counts` / `checks` 取数源**不变**（仓储快照，既有语义） |
| P2-2 FalkorDB `:ID(<Label>)` 口径存疑 | P2 | `falkordb_node_ids` 改为两段探测：先按属性 `` `:ID(<Label>)` `` 查，**查询异常或返回空集时回退 `id(n)`** 并返回其结果；两条都拿不到返回空集 → 端点门按「缺失」退 1（安全侧）。回退抽为 `_falkordb_property_node_ids` / `_falkordb_native_node_ids`，`tests/test_graph_state.py` 钉住「属性命中不回退 / 空集回退 / 异常回退 / 两条都失败为空集 / 门退 1」。**round11 Q2 增补（父代理真机实测）已推翻「bulk 路径不落属性」的口径并改为两态 `None` 守卫，见下文「真机 e2e 增补」节** |
| P2-3 `only_entities` 收窄无 discriminating 用例 | P2 | `test_only_skips_new_rows_of_unselected_entities`：给未选中的 `Col.csv` 追加**真新行**（`COQ2NEWROW`，不参与 RELATES_TO 端点门）→ `--only RELATES_TO` 后 `graph_state.nodes.Col` 不增、`applied.nodes` 不含 Col |
| P2-4 端点门早于 `materialize_new_gen` 未被锁定 | P2 | 负例用例加 `sorted(assets.glob("ontology.lbdb.gen*"))` 前后完全不变断言（与 CURRENT 指针 + 实测计数 + 报告 md5 三条并列） |
| P2-5 `test_import_schema_dispatch` 用 `**kwargs` 吞 `graph_state` | P2 | 桩改 `calls["report"] = {..., **kwargs}`，并让假 `_update_graph` 回填 sentinel `graph_state` → 断言 `"graph_state" in calls["report"]` 且值逐字透传（接线丢失/改名即红） |
| P2-6 过时文档（Q1 ownFiles，**父代理授权 Q2 内补**） | P2 | `docs/specs/metadata.md`：`build_import_report(frames, csv_dir, mode, backend, changes=None, *, applied/graph_state/only)`、`collect_import_counts(frames)` / `run_validation_checks(frames)` / 新增 `read_applied_frames` / `collect_applied_counts`、`peek_changes(entities=None)` / `take_changes(entities=None)`、`govio.graph.graph_state` 条目；`skills/govio-meta/SKILL.md`：报告清单补 `applied` / `graph_state` / `summary.applied_totals`，`changes` 改为「仓储视角会话增量（skipped ≠ 未写入图，真实写入看 applied）」，并新增「只刷部分实体（`meta graph --only`）」小节（端点须已在现图 / 与 rebuild·clear 互斥 / 跳过 assets） |
| minor-7 | minor | `docs/specs/cli.md` 字段表：`queried_at` 在 `backend: none` / 未发起查询时为 `null`，仅查询失败（`_error_state`）才填时间 |
| minor-8 | minor | `docs/specs/cli.md` `--only` 表：即使同时选中某节点标签与其边，端点仍须**已在现图**（门只看现图，不因本轮将写入而放行；owner R4 严格侧口径） |

**Q1 ownFiles 补录授权**：`docs/specs/metadata.md` / `skills/govio-meta/SKILL.md` 属 Q1 ownFiles，本轮由父代理授权在 Q2 补录（PR 描述中标明授权依据）。

### 自证 discriminating（临时改源码验证后已还原）

- 临时注释掉 `ladybug_loader.upsert_csv_to_ladybug` 的 `_NODE_CSVS` 过滤 →
  `test_only_skips_new_rows_of_unselected_entities` **FAILED**（日志 `Col.csv: 5 行 -> Col`）；
  `git checkout -- src/govio/graph/ladybug_loader.py` 还原后绿。
- 临时把 `build_import_report` 的 applied 缺省分支改回 `collect_applied_counts(frames, only)` →
  `test_applied_counts_output_dir_not_repository_snapshot` **FAILED**；还原后绿。

### P1 复现 e2e（真实 CLI，临时 HOME + 临时 ladybug 后端）

dirA = `meta meta`（4 表/17 列/1 数据源）+ `meta rel`（3 条关系）+ 全量 `meta graph`；
dirB = 只 `cp dirA/RELATES_TO.csv`，再 `meta graph --output dirB`：

```
dirA applied : {"mode": "update", "nodes": {"PhysicalTable": 4, "Col": 17, "Datasource": 1},
                "edges": {"HAS_COLUMN": 17, "OWNS": 4, "RELATES_TO": 3}, "totals": 46}
dirB applied : {"mode": "update", "nodes": {}, "edges": {"RELATES_TO": 3}, "totals": 3}
dirB applied_totals: 3
dirB import_counts.nodes : {"PhysicalTable": 4, "Col": 17, "Datasource": 1}   # 仍取仓储快照（既有语义）
dirB graph_state.nodes   : {"PhysicalTable": 4, "Col": 17, "Datasource": 1, "Standard": 0, "Metric": 0, "Dimension": 0}
dirB graph_state.edges   : {"HAS_COLUMN": 17, "OWNS": 4, "COMPLIES_WITH": 0, "RELATES_TO": 3, ...}
dirB summary.status      : pass
```

修复前同样输入会把 dirA 的 4 表/17 列/1 数据源算进 dirB 的 `applied`（仓储全局持久 + `adopt_csv_dir`
不清理）；修复后 `applied` 只含 dirB 实际读到的实体，而 `import_counts`（仓储视角）仍如实报 4/17/1——
两段并列恰好展示了「必须分开读」的理由。

### ② 原 `--only RELATES_TO` 正向不回归

```
assets md before: {'schema.md': 'c7c898434ef279b8040291903f31c055'}
提示: --only 只刷新所选实体，未重新生成 assets；需要最新 assets 时请不带 --only 跑一次完整 meta graph
✓ 校验报告已写入: .../out_a/import-report.json（校验结果: pass）
assets md after : {'schema.md': 'c7c898434ef279b8040291903f31c055'}   # 逐字节不变
only applied    : {"mode": "update", "nodes": {}, "edges": {"RELATES_TO": 3}, "totals": 3}
only changes    : {"added": 0, "updated": 0, "skipped": 0, "deleted": 0}
only graph_state.nodes: {"PhysicalTable": 4, "Col": 17, "Datasource": 1, "Standard": 0, "Metric": 0, "Dimension": 0}
only graph_state.edges: {"HAS_COLUMN": 17, "OWNS": 4, ..., "RELATES_TO": 3, ...}
only summary    : {"status": "pass", ..., "applied_totals": 3}
```

### ③ 端点缺失负例仍退 1 且不留垃圾代文件

```
gen before  : ['ontology.lbdb.gen3', 'ontology.lbdb.gen4']
CURRENT    : ontology.lbdb.gen4
report md5 : e14a75f235edbf857460eda54a65d57f

$ meta graph --output out_bad --assets-dir assets --only RELATES_TO
❌ --only 端点校验失败：1 个端点 node_id 在现图中不存在（示例: PhysicalTable: PTdeadbeef）；
   图未做任何改动。请先不带 --only 跑一次全量 meta graph 把这些节点写入后重试
❌ graph 更新失败（未生成校验报告）
exit=1

gen after  : ['ontology.lbdb.gen3', 'ontology.lbdb.gen4']   # 完全不变（门早于 materialize_new_gen）
CURRENT    : ontology.lbdb.gen4                           # 未切换
report md5 : e14a75f235edbf857460eda54a65d57f             # 未写半截报告
```

## 真机 e2e 增补（FalkorDB 节点 ID 口径修正 + `id(n)` 回退守卫）

父代理用 wslc 起 `falkordb/falkordb:latest`（宿主 16379）真机实测后，发现两处**与既有文档
相反 / 未记录**的事实，本轮据此修正实现、测试与文档：

| 事实 | 内容 |
|---|---|
| F1 | bulk（`--mode rebuild`，`falkordb-bulk-loader --nodes-with-label`）加载后 `` n.`:ID(<Label>)` `` **是节点属性**，实测 `` MATCH (n:PhysicalTable) RETURN n.`:ID(PhysicalTable)` `` 返回 `PT11B596C1`；而 `id(n)` 返回的是**引擎内部数字 id**（0、1、…）。此前文档「bulk 路径 `:ID(...)` 不落为属性、故回退 `id(n)`」是把 `metadata/caliber.py` 关于 Cypher 写入的注释误推广 |
| F2 | 因此 `id(n)` 回退是隐患：属性探测真返回空集而走了 `id(n)` 时，数字与字符串 node_id 比较 → **所有端点被误判为缺失**，报错误导（本该是「无法校验」）→ 需守卫 |
| F3 | graph_state 在 falkordb 上 `available=true`，6 节点 9 边计数与 ladybug 一致（PhysicalTable 4 / Col 17 / Datasource 1 / RELATES_TO 3 / HAS_COLUMN 17 / OWNS 4）；`--only RELATES_TO` 端点门通过、退出 0；端点篡改 → `❌ --only 端点校验失败：1 个端点 node_id 在现图中不存在（示例: PhysicalTable: PTdeadbeef）…`、退出 1、图内 RELATES_TO 计数前后均为 3（零写入） |

改动：

| 文件 | 改动 |
|---|---|
| `src/govio/graph/graph_state.py` | `falkordb_node_ids` 改为「可靠结果 / `None`（不可靠）」两态：属性探测非空且值均为**非空字符串** → 直接采用；属性为空或异常才试 `id(n)`；`id(n)` 出现**任何非字符串值**或为空 → 返回 `None`（不得当成空集）。docstring 写明 F1/F2 实测口径；Ladybug 侧不变 |
| `src/govio/cli/meta/graph_ops.py` | `_existing_node_ids` / `_verify_only_endpoints` 透传 `None`（后者类型改为 `tuple[int, list[str]] | None`）；`_check_only_endpoints` 新增「无法可靠校验」分支：`❌ --only 端点校验失败：无法在现图中可靠校验端点 node_id（FalkorDB 节点 ID 口径不匹配或图不可查），图未做任何改动` + 先全量重建 / 检查 `:ID(<Label>)` 属性提示 → 退出 1（空集仍走既有「端点缺失」分支） |
| `tests/test_graph_state.py` | 按两态重写：属性命中不回退 / 属性空但 `id(n)` 给字符串 → 采用 / 属性给数字 → 转回退 / `id(n)` 给数字 → `None` / 两探针异常 → `None` / 任一标签不可靠 → 整体 `None`；门侧补齐三分支（`None` → 「无法可靠校验」、部分命中 → 「端点缺失」、全命中 → 放行），并用 `_update_graph` + loader spy 证明 `None` 分支**写图前中止**（loader 零调用、`report_state` 未回填） |
| `tests/test_real_falkordb.py`（新增） | 真机集成用例（`@pytest.mark.integration` + `GOVIO_REAL_FALKORDB=1`，默认 skip；连 `GOVIO_FALKORDB_HOST`:`GOVIO_FALKORDB_PORT`（默认 `localhost:16379`）的**既有**服务，图名独立 `govio_q2_it`，用例前后 `delete_falkordb_graph` 清理，不自起容器）：① 4 表/17 列/3 边 rebuild 后 `graph_state` 锁定 F3 具体值；② `` n.`:ID(PhysicalTable)` `` 属性真实存在且等于 CSV `:ID` 集合、`id(n)` 全为 int（锁 F1/F2 前提）；③ `--only RELATES_TO` 门通过且 RELATES_TO 仍 3；④ 端点篡改（`PTdeadbeef`）→ 退出 1 + 「1 个端点 node_id 在现图中不存在」+ 计数不变 + 失败目录无报告 + 原报告逐字节不变（零写入） |
| `docs/specs/graph.md` | 端点段 FalkorDB 口径改写为 F1/F2 实测事实 + 两态守卫 + 两条失败分支消息；签名 `falkordb_node_ids(...) -> dict[str, set[str]] | None`；新增真机用例说明（`GOVIO_REAL_FALKORDB=1` + 本地服务 / 端口 / 图名） |
| `docs/specs/cli.md` | `--only` 表新增「端点门：无法可靠校验」行（独立消息 + 退出码 1，不把「校验不了」报成「端点全缺失」），端点完整性行补 FalkorDB 两态口径 |
| `docs/specs/metadata.md` | `graph_state` 条目补 `None`（两态不可靠）语义 |
| `skills/govio-meta/SKILL.md` | `--only` 小节补「无法可靠校验也是失败」一条 |

验证（本分支 `bd32389` 基线 991 passed / 37 skipped）：

- `uv run --no-sync ruff check .` → All checks passed
- `uv run --no-sync ruff format --check .` → 143 files already formatted
- `uv run --no-sync lint-imports` → Contracts: 5 kept, 0 broken
- `uv run --no-sync -m pytest tests/ -q` → **997 passed, 41 skipped**（+6 单测：`tests/test_graph_state.py` 5→11；+4 integration 默认 skip）
- `GOVIO_REAL_FALKORDB=1 uv run --no-sync -m pytest tests/test_real_falkordb.py -v` → **4 passed**（wslc `falkordb/falkordb:latest` @ 16379）

真机纪律：容器自行起停（`wslc run -d --name govio-falkordb-q2 -p 16379:6379`），跑完 `wslc stop`
+ `wslc remove` 并 `wslc list` 确认无残留（不留常驻服务给后续用例）。

## 已知风险 / 未覆盖

- **FalkorDB 路径已真机实测**（见上节 F1–F3）：`falkordb_graph_state` 计数与 ladybug 同口径；
  `falkordb_node_ids` 按实测口径重写为两态（`id(n)` 的数字内部 id 不再参与比较），探测不可靠时
  端点门报「无法可靠校验」退 1。真机未覆盖到的部分：`upsert_csv_to_falkordb(only_entities)` 只验了
  `only_entities=["RELATES_TO"]`（RELATES_TO 计数 3 不变），未逐实体比对全部实体的收窄行为。
- `import_counts` / `checks` 仍取仓储 `snapshot()`（既有语义，本轮只改 `applied` 的取数源）：
  共享仓储/多目录时 `import_counts` 仍可能含别的目录实体，对账请以 `applied` + `graph_state`
  为准（cli.md / metadata.md 已写明）。
- 端点门对**图查询异常**（非 `backend=none`）不静默回退 CSV：直接经 `❌ 导入 Ladybug 失败: …`
  退出 1，避免用可能过期的 CSV 放行写入（宁可失败也不写错图）。
- `import_counts`/`checks` 仍是全量 CSV 口径（`--only` 不收窄），已在 cli.md 写清；
  若后续需要「本次范围」的校验口径，应另开字段而不是改 `checks` 语义。
- `--only` 不重生成 assets（按 R5 明示跳过），因此「先 `--only` 再要求最新 assets」的用户需
  额外跑一次全量 `meta graph`（stdout 提示已引导）。

## 不做的（nonGoals 复核）

- 不改 `--mode update` 的 MERGE「只 upsert 不删旧键」语义（改名口径仍要 rebuild）
- 不新增图后端、不改 FalkorDB bulk 路径实体清单（COMPLIES_WITH 缺口归 backlog B7）
- 不改 CSV 表头/格式与 assets 生成内容
- 不做「只更新但不写报告」的静默模式
