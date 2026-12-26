# Q3 govio-cli query 错误输出可读化 — progress.md

## 目标

非法 Cypher（保留字别名、不存在的节点标签/边类型、语法错误）不再裸甩整段 Python
traceback 与 100+ token 的期望列表，归一为 ≤2 行的可读错误 + 可操作提示，退出码契约
不变（1）。

依据：`docs/task-plan.json` round11 → Q3（goal/background/deliverables/acceptance/
nonGoals/risks/ownFiles）+ round11.decisions「5-query退出码」（owner 2026-12-26 裁决：
退出码维持 1，输出 ≤3 行「❌ 查询失败: <原因>」+ 可操作提示，完整 traceback 仅
`GOVIO_DEBUG=1` 时输出），以及父代理定稿的落点 1–8（本轮不再改口径）。

## 取证（改前行为）

2026-12-26 govio-map 会话三次查询失败：① `RETURN ... AS desc` 撞 Ladybug/DuckDB 保留字
（`Parser exception: mismatched input 'desc' expecting {ADD, ALTER, ...}` + 100+ token）；
② `MATCH (m:Metric)` 节点标签不存在、③ `RELATES_TO` 边类型不存在（均为
`Binder exception: Table X does not exist`）。CLI 侧 `except ValueError: raise` 把图层
包装的 `ValueError` 原样抛给进程 → stderr 整段 traceback；而 `.pi/APPEND_SYSTEM.md`
禁止管道截断 govio-cli 输出，agent 只能反复试错。

真实报文（本轮 e2e 复现，Ladybug）：
`Generated Cypher Statement is not valid\nParser exception: mismatched input 'desc'
expecting {ADD, ALTER, ...} (line: 1, offset: 41)\n"MATCH ..."\n      ^^^^`。

## 改动清单

| 文件 | 改动 |
|---|---|
| `src/govio/graph/error_text.py`（新增） | 错误清洗单点：`describe_cypher_error(exc, *, schema_path=None) -> (原因, 提示)`。剔噪声行（包裹行 / `Traceback` / `File "` / `During handling...` / `^^^^` 指示符），原因取首个有效行、保留 `Parser exception:`/`Binder exception:` 前缀与 offset（offset 单独成行时补回），超长期望列表折叠为 `expecting {ADD, ALTER, ANALYZE, AS, ATTACH, BEGIN, …}`（保留前 6 个 token），单行 ≤300 字符（截断 `…` 且保住行尾 offset）。提示按 `mismatched input '<word>'` / `Table <X> does not exist` / 其它三类映射，`schema.md` 只在 `schema_path` 可达时指向 |
| `src/govio/cli/query.py` | 新增 `_fail_invalid_cypher(exc)`：`logger.exception` 落 `~/.govio/logs/query_*.log`（无论 DEBUG）、stderr 打 `❌ 查询失败: <原因>` + 可选 `   提示: <提示>`、`GOVIO_DEBUG=1` 时 `traceback.print_exception` 回显原始栈帧、`sys.exit(1)`；`cmd_ladybug`/`cmd_falkordb` 的 `except ValueError: raise` 改为调它；`query()` 外层 `except ValueError: raise` 改为 `_fail("查询执行失败: ...")`（非 Cypher 的 ValueError 走既有双路输出，任何路径都不裸抛）；`SCHEMA_HINT_PATH` 提供 schema.md 探测路径（不 import `cli.meta`，避免把 metadata 加载链带入 query 启动路径） |
| `tests/test_query_error_text.py`（新增，12 用例） | 清洗单点单测：真实保留字报文（类别+offset+期望列表折叠+提示改别名/反引号）、Binder 标签/边类型报文（`label(n)`/`type(r)` 提示）、schema.md 可达/不可达、纯语法错误（通用提示 + `GOVIO_DEBUG=1`）、offset 补回、乱序噪声行、超长截断保 offset、仅包裹行兜底、异常对象与字符串等价；统一断言「单行 / 不含 Traceback·File "·Generated Cypher / ≤300 字符」 |
| `tests/regression/test_query_cli.py` | Q10 由「ValueError 传播」改写为「stderr 2 行 + stdout 空 + 退出码 1 + 无栈帧」；新增 Q10a 保留字别名、Q10b 不存在的节点标签、Q10c 不存在的边类型（≤3 行）、Q10d `GOVIO_DEBUG=1` 含 `Traceback` 且退出码仍 1（均走真实 ladybug 后端） |
| `tests/test_exit_codes.py` | 新增 2 用例：ladybug 桩下非法 Cypher 的 stderr-only 形状；falkordb 桩下同一清洗路径（保留字提示） |
| `tests/regression/README.md` | Q10 期望改写 + Q10a–Q10d 行 |
| `docs/specs/cli.md` | query 段：`_fail_invalid_cypher` 列入函数清单；退出码表把「异常传播」行改为「退出码 1 / stderr 2 行 / stdout 空」；新增「非法 Cypher 错误输出契约」小节（输出形状、原因清洗规则、提示映射表、`GOVIO_DEBUG=1`、日志、与 `_fail` 双路输出的差异说明、nonGoals） |
| `skills/govio-query/SKILL.md` | 新增「查询失败处理」小节：两行错误语义、禁止管道截断、提示即下一步动作（保留字改别名/反引号；标签/边类型先查 `label(n)`/`type(r)` 或 schema.md）、`GOVIO_DEBUG=1` 与日志（父代理授权最小改动，见下） |

## 契约（实现后）

| 维度 | 结果 |
|---|---|
| 非法 Cypher 输出 | stderr 第 1 行 `❌ 查询失败: <原因>`，有提示时第 2 行 `   提示: <提示>`（≤2 行） |
| 非法 Cypher stdout | **空**（与 `_fail` 双路输出有意不同，specs/cli.md 已写明） |
| 退出码 | 1（owner 裁决，govio-map 等消费方契约不变） |
| `GOVIO_DEBUG=1` | stderr 额外含 `Traceback (most recent call last)` 与原始 `Generated Cypher...` 报文，退出码仍 1 |
| 日志 | 完整异常恒入 `~/.govio/logs/query_{YYYYMMDD}.log`（`logger.exception`） |
| 不动 | 合法查询输出形状 / `.govio/output-*.json` / `_fail` 其它失败双路输出 / `GovioLockError`(5)、`GovioLockFatal`(6) |

## 测试

| 层 | 覆盖 |
|---|---|
| 单点单测 | `tests/test_query_error_text.py`（12 用例，真实报文片段） |
| 真实后端 CLI | `tests/regression/test_query_cli.py::test_q10*`（Q10 / Q10a / Q10b / Q10c / Q10d） |
| 桩后端 CLI | `tests/test_exit_codes.py`（ladybug 桩 + falkordb 桩） |
| 零回归 | `tests/test_query_output.py` 与 `test_skill_cli_contract.py` golden 未改语义，全绿 |

门禁（本轮）：`ruff check .` 通过；`ruff format --check .` 144 files already formatted；
`lint-imports` 5 kept / 0 broken；`pytest tests/ -q` **1009 passed / 37 skipped**
（基线 991/37，+18）。

## e2e（真实 CLI：临时 HOME + 临时 ladybug 后端）

建图链路：`data/chocolate.db` → `meta meta --source duckdb --schemas chocolate
--datasource local_duckdb`（1 数据源/4 表/17 字段）→ `meta graph --mode rebuild`
（`ontology.lbdb.gen1` + `CURRENT` 指针，assets 生成到 cwd 的
`.agents/skills/govio/assets/`）。

三例 stderr 原文与退出码：

```
$ govio-cli query -c "MATCH (t:PhysicalTable) RETURN t.name AS desc"
EXIT=1   stdout 0 行 / stderr 2 行
❌ 查询失败: Parser exception: mismatched input 'desc' expecting {ADD, ALTER, ANALYZE, AS, ATTACH, BEGIN, …} (line: 1, offset: 41)
   提示: “desc” 可能是 Cypher/SQL 保留字（与语句关键字撞名）：换个别名（如 AS order_desc），或用反引号包裹（AS `desc`）

$ govio-cli query -c "MATCH (m:Metric) RETURN m.code, m.name LIMIT 300"
EXIT=1   stdout 0 行 / stderr 2 行
❌ 查询失败: Binder exception: Table Metric does not exist.
   提示: 节点标签/边类型 “Metric” 在图中不存在：用 MATCH (n) RETURN DISTINCT label(n) 查可用节点标签，用 MATCH ()-[r]->() RETURN DISTINCT type(r) 查可用边类型；也可读 .agents/skills/govio/assets/schema.md（图模式与标签清单）

$ govio-cli query -c "MATCH ()-[r:NO_SUCH_EDGE]->() RETURN r LIMIT 300"
EXIT=1   stdout 0 行 / stderr 2 行
❌ 查询失败: Binder exception: Table NO_SUCH_EDGE does not exist.
   提示: 节点标签/边类型 “NO_SUCH_EDGE” 在图中不存在：用 MATCH (n) RETURN DISTINCT label(n) 查可用节点标签，用 MATCH ()-[r]->() RETURN DISTINCT type(r) 查可用边类型；也可读 .agents/skills/govio/assets/schema.md（图模式与标签清单）
```

合法查询输出形状未变：

```
$ govio-cli query -c "MATCH (d:Datasource)-[:OWNS]->(t:PhysicalTable) RETURN d.datasource_name AS ds, t.full_table_name AS tbl ORDER BY tbl LIMIT 300"
EXIT=0   stderr 0 行
Result output: .govio\output-20261226225830432059.json rows: 4 columns: ["ds", "tbl"]
[{"ds": "local_duckdb", "tbl": "local_duckdb.chocolate.dim_channel"}, ...]
# 文件同源 records（UTF-8 JSONL，字段名取 RETURN 别名）
```

`GOVIO_DEBUG=1` 回显栈帧（前 6 行，退出码仍 1，stdout 仍 0 行）：

```
❌ 查询失败: Binder exception: Table Metric does not exist.
   提示: 节点标签/边类型 “Metric” 在图中不存在：…
Traceback (most recent call last):
  File "D:\Work\gov-io\govio\src\govio\graph\ladybug_graph.py", line 166, in query_with_columns
    result = self._conn.execute(query, params or {})
  File "...\ladybug\connection.py", line 843, in execute
```

日志侧核对：`~/.govio/logs/query_20261226.log` 有 5 条 `非法 Cypher:` 记录，且每条都带
完整 traceback（含 `ValueError: Generated Cypher Statement is not valid` 与 `__cause__`）。

## 授权与边界记录

- `skills/govio-query/SKILL.md` 不在 Q3 ownFiles 内：父代理在派单里明确授权「按需最小
  改动，progress.md 记授权依据」——本文件据此新增「查询失败处理」小节，只对齐新的失败
  输出语义，不动查询模板与其它内容。
- `docs/specs/graph.md`（graph 层归属文档）未改动：Q3 ownFiles 不含它，且
  `graph/error_text.py` 是纯文本工具、不改两后端 `query_with_columns` 的异常包装契约；
  其对外契约（CLI 错误输出）已在 `docs/specs/cli.md` 完整记录。
- 未触碰 `src/govio/cli/meta/**`、`src/govio/metadata/**`（Q1/Q2 领地）；
  `pyproject.toml` / `uv.lock` 未提交；未 push / 未开 PR / 未改 `docs/task-plan.json`。

## 遗留风险

1. FalkorDB 真实错误文案未经真机验证（本机无 Redis 服务）：提示分类用的
   `mismatched input` / `Binder exception` 是 Ladybug 文案；FalkorDB 文案不同时会降级为
   通用提示（原因行仍单行可读），需在有服务的环境补一例真机取证。
2. Ladybug 错误文案随版本漂移时，提示可能退回通用提示；原因提取（首个有效行 + offset）
   不受影响，属设计内的降级。
3. 非法 Cypher 的 stdout 由「双路输出」变为「空」属契约收紧：本仓库内消费点已核
   （仅 `govio.cli.main` 调用 `query()` 且只看退出码），外部 `govio-map` 侧需以其
   退出码 + stderr 为准（specs/cli.md 已写明）。

---

## 评审处置（round11 Q3 评审：1 P1（BLOCK）+ 8 项 P2/minor，父代理已裁决）

本节记录评审后的第 2 个提交；下文的提示文案与 e2e 输出**取代**上文旧文案
（P1 修复前 Ladybug 提示误用了 `type(r)`，会在 Ladybug 上二次报错）。

### P1 提示探针句按后端方言分支（BLOCK 原因，已修）

事实（本机 Ladybug 0.19 实测，探针脚本直连 `LadybugGraph`）：

| 探针 | Ladybug 0.19 结果 |
|---|---|
| `MATCH (n) RETURN DISTINCT label(n) AS label` | ✅ `[['Col'], ['PhysicalTable'], ['Datasource']]` |
| `MATCH ()-[r]->() RETURN DISTINCT label(r) AS type` | ✅ `[['OWNS'], ['HAS_COLUMN']]` |
| `MATCH ()-[r]->() RETURN DISTINCT type(r) AS type` | ❌ `Catalog exception: function TYPE does not exist.` |
| `MATCH (n) RETURN DISTINCT type(n) AS label` | ❌ `Catalog exception: function TYPE does not exist.` |
| `MATCH (n) RETURN DISTINCT labels(n) AS label` | ✅ 可用（Ladybug 兼容 labels()） |

FalkorDB 参考实现（`graph/falkordb_graph.py`）：节点标签 `labels(n)` / `CALL db.labels()`，
边类型 `type(r)`。

修法：`describe_cypher_error(exc, *, schema_path=None, backend=None)` 新增 `backend`；
`cmd_ladybug` 传 `"ladybug"`、`cmd_falkordb` 传 `"falkordb"`、`query()` 边界之外（库内直接
调用）为 `None`。探针句：

- ladybug：`MATCH (n) RETURN DISTINCT label(n) AS label` /
  `MATCH ()-[r]->() RETURN DISTINCT label(r) AS type`
- falkordb：`MATCH (n) RETURN DISTINCT labels(n) AS label` /
  `MATCH ()-[r]->() RETURN DISTINCT type(r) AS type`
- `backend=None`：不给 Cypher，只给「先查图中现有节点标签与边类型」+ assets `schema.md` 路径

`docs/specs/cli.md` 提示映射表按后端改写；`skills/govio-query/SKILL.md` 同步（后端表下加
方言差异提示 + 「查询失败处理」按后端列探针句）。FalkorDB 分支本机无服务，文档如实标注
「按仓内 `falkordb_graph.py` 参考实现口径、未真机验证」。

### P2 / minor 处置

| 项 | 改动 | 测试 |
|---|---|---|
| P2-1 `Cannot find property <p> for <var>` | 新增分类：提示「属性名可能拼错：属性 “p”（变量 v）在图里不存在；查 <schema.md> 的属性清单，或 `MATCH (n:<Label>) RETURN * LIMIT 1` 看实际属性名」；`backend=None` 时只给 schema.md 措辞。Ladybug 0.19 实测 `RETURN *` 可用（返回节点 map） | `test_missing_property_payload_hints_spelling_and_return_star`、`test_missing_property_hint_without_backend_omits_cypher`、e2e Q10e |
| P2-2 `~~~` 指示符漏过滤 | `_is_noise`: `"^" in line and set(line) <= _CARET_CHARS` → `line and set(line) <= _CARET_CHARS` | `test_tilde_indicator_line_is_stripped_as_noise`（纯 `~~~~~~~` 行） |
| P2-3 回显行论证不成立 | 选 ①：`_is_noise` 新增「整行引号包裹的 Cypher 回显」过滤（`^".*"$`）；回显排在错误前也不进原因 | `test_echo_line_before_error_does_not_become_reason` |
| P2-4 `_with_offset` 丢 `line:` | `_LINE_RE = line:\s*(\d+)`；三态：`(line: L, offset: N)` / `(offset: N)` / `(line: L)` | `test_offset_backfill_three_states`（三态参数化）+ 更新 `test_offset_from_following_line_is_appended` |
| P2-5 非标识符 token 的荒谬建议 | `mismatched input '<x>'` 仅在 `x.isidentifier()` 时给保留字提示，否则通用提示 | `test_mismatched_non_identifier_token_is_not_called_reserved_word`（`)` / `<EOF>` / ` =>`） |
| P2-6 `graph.md` 缺 `error_text.py` 留痕 | `docs/specs/graph.md` 新增「error_text.py（非法 Cypher 错误清洗）」小节（职责/输入输出/契约指向 cli.md/后端方言差异一句） | — |
| P2-7 「完整异常恒 `logger.exception`」无测试 | — | `test_invalid_cypher_logs_full_exception`（caplog：message 含「非法 Cypher」且 `exc_info` 非空） |
| P2-8 锁异常退出码被吞（pre-existing） | `query()` 在通用 `except Exception` 前显式 `except (GovioLockError, GovioLockFatal): raise`，由 `cli.main` 映射 5/6；`cli.md` 锁段补一句说明 query 同样适用 | `test_query_lock_error_keeps_global_exit_code`（5/6 参数化） |
| minor-a | `tests/regression/test_query_cli.py` Q10c `len(lines) <= 3` → `== 2` | 同文件 |
| minor-b | `tests/test_exit_codes.py` 模块级单例 `INVALID_CYPHER_ERROR` → `_invalid_cypher_error()` 工厂（避免同一异常对象重复 raise 叠加 traceback） | 同文件 |

### 授权与边界（本轮）

- `docs/specs/graph.md` 不在 Q3 ownFiles：**父代理在派单里明确授权补 3-5 行留痕**，本次新增
  该小节（职责 + 输入/输出 + 契约指向 cli.md + 后端方言一句）。
- `docs/specs/README.md` 未改：其 `govio.graph` 行已映射到 graph.md，无需额外一句。
- 未 push / 未开 PR / 未升版 / 未改 `docs/task-plan.json` / 未动 `pyproject.toml` 与 `uv.lock`。

### 门禁（本轮）

```
uv run --no-sync ruff check .            → All checks passed!
uv run --no-sync ruff format --check .   → 144 files already formatted
uv run --no-sync lint-imports            → Contracts: 5 kept, 0 broken.
uv run --no-sync python -m pytest tests/ -q → 1025 passed, 37 skipped（基线 1009/37，+16）
```

### e2e（真实 Ladybug 图 + 临时 HOME，`meta` 链路的 graph_csv 建库）

① 按 **Ladybug 版本提示句原样执行**（真实 CLI，EXIT=0）：

```
$ govio-cli query -c "MATCH (n) RETURN DISTINCT label(n) AS label"
Result output: .govio\\output-20261226231335536924.json rows: 3 columns: ["label"]
[{"label": "Col"}, {"label": "PhysicalTable"}, {"label": "Datasource"}]

$ govio-cli query -c "MATCH ()-[r]->() RETURN DISTINCT label(r) AS type"
Result output: .govio\\output-20261226231337022523.json rows: 2 columns: ["type"]
[{"type": "OWNS"}, {"type": "HAS_COLUMN"}]
```

② 三种非法 Cypher（均 EXIT=1 / stdout 0 行 / stderr 2 行，提示已是 Ladybug 方言）：

```
$ govio-cli query -c "MATCH (t:PhysicalTable) RETURN t.name AS desc"
❌ 查询失败: Parser exception: mismatched input 'desc' expecting {ADD, ALTER, ANALYZE, AS, ATTACH, BEGIN, …} (line: 1, offset: 41)
   提示: “desc” 可能是 Cypher/SQL 保留字（与语句关键字撞名）：换个别名（如 AS order_desc），或用反引号包裹（AS `desc`）

$ govio-cli query -c "MATCH (m:Metric) RETURN m.code, m.name LIMIT 300"
❌ 查询失败: Binder exception: Table Metric does not exist.
   提示: 节点标签/边类型 “Metric” 在图中不存在：用 MATCH (n) RETURN DISTINCT label(n) AS label 查可用节点标签，用 MATCH ()-[r]->() RETURN DISTINCT label(r) AS type 查可用边类型；也可读 .agents/skills/govio/assets/schema.md（图模式与标签清单）

$ govio-cli query -c "MATCH ()-[r:NO_SUCH_EDGE]->() RETURN r LIMIT 300"
❌ 查询失败: Binder exception: Table NO_SUCH_EDGE does not exist.
   提示: 节点标签/边类型 “NO_SUCH_EDGE” 在图中不存在：用 MATCH (n) RETURN DISTINCT label(n) AS label 查可用节点标签，用 MATCH ()-[r]->() RETURN DISTINCT label(r) AS type 查可用边类型；也可读 .agents/skills/govio/assets/schema.md（图模式与标签清单）
```

③ 属性名错误（EXIT=1 / stdout 0 行 / stderr 2 行）：

```
$ govio-cli query -c "MATCH (t:PhysicalTable) RETURN t.no_such_prop LIMIT 300"
❌ 查询失败: Binder exception: Cannot find property no_such_prop for t.
   提示: 属性名可能拼错：属性 “no_such_prop”（变量 t）在图里不存在；查 .agents/skills/govio/assets/schema.md 的属性清单，或 MATCH (n:<Label>) RETURN * LIMIT 1 看实际属性名
```

④ 合法查询零回归（EXIT=0，stdout 2 行 / stderr 0 行）：

```
$ govio-cli query -c "MATCH (d:Datasource)-[:OWNS]->(t:PhysicalTable) RETURN d.datasource_name AS ds, t.full_table_name AS tbl ORDER BY tbl LIMIT 300"
Result output: .govio\\output-20261226231348540377.json rows: 2 columns: ["ds", "tbl"]
[{"ds": "local", "tbl": "local.main.customers"}, {"ds": "local", "tbl": "local.main.orders"}]
```

⑤ `GOVIO_DEBUG=1`（EXIT=1，stderr 22 行：2 行提示 + `Traceback (most recent call last)` 与原始
`Generated Cypher Statement is not valid`）；日志 `~/.govio/logs/query_20261226.log` 本轮 5 条
`非法 Cypher:` 记录，每条带完整 traceback。

⑥ 锁异常退出码（一次性桩，`query()` 显式重抛 → `cli.main` 映射）：

```
GovioLockError -> EXIT= 5
GovioLockFatal -> EXIT= 6
```

### 遗留风险（更新）

1. FalkorDB 探针句（`labels(n)` / `type(r)`）与真实错误文案仍未真机验证（本机无 Redis
   服务）：文案不同时提示降级为通用提示，原因提取不受影响。
2. Ladybug 文案随版本漂移只影响提示命中；`Cannot find property` 分类依赖 Ladybug 现行文案。
3. 提示里的 `MATCH (n:<Label>) RETURN * LIMIT 1` 用 `<Label>` 占位（错误文本只给变量名、
   不给标签），agent 需自行替换标签。
4. 锁异常由 `query()` 显式重抛属预存缺口顺带修复（`cli/main.py` 与 docs 早承诺 5/6，
   `query()` 的通用兜底此前会吞成 1），非本轮引入。

---

## FalkorDB 真机事实补录（父代理实测，改文档口径、不改行为）

父代理用 `wslc` 拉起 `falkordb/falkordb:latest`（宿主端口 16379）完成了 Q3 遗留风险 1
的真机取证。**只改文档口径，不改任何代码与行为**；`describe_cypher_error()` 的清洗与
分类逻辑零改动。

### 实测事实

| 探针 / 语句 | FalkorDB 结果 |
|---|---|
| `MATCH ()-[r:NO_SUCH_EDGE]->() RETURN r` | `EXIT=0`、空结果——**不存在的边类型不报错** |
| （同理不存在的节点标签） | `EXIT=0`、空结果——不报错 |
| `MATCH (n RETURN n` | `Invalid input 'RETURN': expected ')', errCtx: CYPHER MATCH (n RETURN n, pos 15`——位置字段是 **`pos N`** |
| `MATCH (n) RETURN DISTINCT labels(n) AS label` | ✅ 可用，返回**数组**（如 `["PhysicalTable"]`） |
| `MATCH ()-[r]->() RETURN DISTINCT type(r) AS type` | ✅ 可用 |

对照 Ladybug 侧（本机 0.19 实测，见上文 P1）：`label(n)` / `label(r)` 可用，
`type(r)` 报 `Catalog exception: function TYPE does not exist`；`NO_SUCH_EDGE` 报
`Binder exception: Table NO_SUCH_EDGE does not exist`。

### 口径结论

1. **「节点标签/边类型不存在」提示只在 Ladybug 侧生效**。FalkorDB 对未知 label / 边类型
   返回空结果而非报错，所以该分类在 FalkorDB 上实际不会被触发（`Binder exception`
   文案本身是 Ladybug 的）。FalkorDB 侧的空结果不是语法问题。
2. FalkorDB 语法错误的位置是 **`pos N`**，与 Ladybug 的 `offset N` 不同。Q3 的清洗按
   **原文保留** `pos N`，不归一成 `offset`（`_OFFSET_RE`/`_LINE_RE` 只认 `offset:`/`line:`，
   `pos N` 原样留在原因行里），原因仍是单行、仍 ≤300 字符。
3. FalkorDB 探针句（`labels(n)` / `type(r)`，注意 `labels()` 返回数组）**真机可用**，
   原文案「未真机验证」不再成立。

### 改动（文档）

| 文件 | 改动 |
|---|---|
| `docs/specs/cli.md` | 提示映射表 `Binder exception: Table <X> does not exist` 行：FalkorDB 口径由「本机无服务、未真机验证」改为「`falkordb/falkordb:latest` 真机实测」，并注明 `labels(n)` 返回数组；表后新增「后端的两个事实差异」两条（未知类型返回空结果 → 该提示仅 Ladybug 生效；`pos N` 原文保留不归一为 `offset`） |
| `docs/specs/graph.md` | `error_text.py` 小节：后端方言 bullet 把 FalkorDB 改为真机实测，并新增「提示触发的前端事实」bullet（空结果 / `pos N`） |
| `skills/govio-query/SKILL.md` | 后端差异引言句改为已实测（`labels(n)` 返回数组）；「查询失败处理」加一条给 agent 的纪律：FalkorDB 上不存在的 label/边类型**不报错而是空结果**，别把空结果当语法问题反复改查询（只有 Ladybug 报 `Binder exception`），并说明 `pos N` 与 `offset N` 的差异 |
| `docs/tasks/Q3-query-error-concise/status.json` | 遗留风险 1 由「FalkorDB 未真机验证」改为「已真机实测（见 progress）」，并记本节的文档补录 |

### 边界

- 代码未改：`src/govio/graph/error_text.py` 与 `src/govio/cli/query.py` 零 diff
  （`pos N` 不被 `_OFFSET_RE` 匹配、原样保留，符合实测原文口径）。
- `error_text.py` 模块 docstring 里「FalkorDB 侧按 `falkordb_graph.py` 的参考实现用
  `labels(n)` / `type(r)`」属**弱于事实**的表述（不是错述），本轮按「只动文档」的派单
  范围未改；后续如需统一口径可一行改为「真机实测」。
- 未 push / 未开 PR / 未升版 / 未改 `docs/task-plan.json` / 未提交 `pyproject.toml`、`uv.lock`。
