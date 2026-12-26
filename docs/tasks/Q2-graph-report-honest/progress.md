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
- `uv run --no-sync ruff format --check .` → 141 files already formatted
- `uv run --no-sync python -m pytest tests/` → **984 passed, 37 skipped**（基线 969/37，+15）

## 已知风险 / 未覆盖

- **FalkorDB 路径未真机实测**（本机无 FalkorDB 服务）：`falkordb_graph_state` /
  `falkordb_node_ids` / `upsert_csv_to_falkordb(only_entities)` 按 loader 既有写入口径
  （ID 属性名 `` `:ID(<Label>)` ``）实现，失败一律降级为 `available=false` + reason，不会改变退出码；
  建议在有 FalkorDB 的环境补一条 e2e。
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
