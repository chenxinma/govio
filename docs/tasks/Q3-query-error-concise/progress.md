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
