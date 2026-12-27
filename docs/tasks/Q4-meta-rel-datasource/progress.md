# Q4 meta rel --datasource — progress.md

## 目标

给 `meta rel` 增加 `--datasource <name>`，让「两段式表名」（`schema.table` / 裸 `table`）在
**指定数据源作用域**下被**确定性**解析，取代 Q1 的全局后缀猜测；跨数据源矛盾必须报错
而不是静默取到另一个数据源的同名表（owner 2026-12-27 明确接受）。

依据：round11 Q1 遗留缺口——`chocolate.fact_sales` 这类缺数据源段的引用在「同一目录有
多个数据源同名 schema.table」时只能多候选报错，用户无法表达「我指的是哪个数据源」。

## 语义（实现后，未放宽）

`RelationshipLoader(json_path, df_tables, df_columns, *, datasource=None)`，解析顺序：

| 顺序 | 条件（`datasource = X`） | 结果 |
|---|---|---|
| a | 引用精确命中某条 `full_table_name` | 第一段（数据源）`== X` → 直接用；不一致 → 报错「表 '<full>' 属于数据源 'A'，与 --datasource 'X' 不一致」（附「或把 --datasource 改为 'A'」） |
| b | 未精确命中，`<X>.<引用>` 精确命中 | 用该行（`schema.table` 与裸 `table` 都靠这一步确定性解析；`logger.info` 记映射） |
| c | 仍不命中 | 只在数据源 `X` 作用域内（`full_table_name` 第一段 `== X`）做后缀唯一匹配：唯一则用；0 或多候选报错 |

- 不带 `--datasource`：走 Q1 原路径（`_resolve_by_suffix_unique`，全局唯一后缀补全 +
  0/多候选报错），**行为与文案逐字节不变**，Q1 用例零回归。
- 错误文案区分三态：「表不属于 X」（跨源矛盾）/「表在 X 内不存在（无候选）」/
  「表在 X 内有 N 个候选（…）」（候选只列 X 内的表）。
- `--datasource X` 必须是 `--output` 目录已声明的数据源：`step_rel_export` 从仓储的
  `Datasource` 帧（业务键列 `datasource_name`）校验，不存在 → stderr
  `❌ 数据源 'X' 不存在（可用: a、b）` + 退 1，不写 CSV；目录没有 `Datasource.csv`
  （无法校验作用域）→ `❌ 无法校验 --datasource 'X'：本目录没有 Datasource.csv，请先运行 meta meta`
  + 退 1（fail-closed，不静默降级成全局解析）。
- 成功文案逐字节不变：`✓ RELATES_TO 已导出: N 个关系 来自[<file>]`；0 有效关系不动 CSV + 退 1
  （Q1 口径不变）。作用域补全同样累计进 `loader._autocompletions`，因此「表引用未使用
  全限定名 … 建议直接改写文件」汇总告警沿用 Q1 文案（不新增文案）。

## 改动清单

| 文件 | 改动 |
|---|---|
| `src/govio/metadata/relationship.py` | `RelationshipLoader.__init__` 增 keyword-only `datasource`；`_validate_table_exists` 改为「精确命中（含跨源校验）→ 作用域解析 → 全局后缀」三段分派；新增 `_datasource_of` / `_record_completion` / `_fail_resolution` / `_resolve_in_datasource`，把 Q1 的全局后缀匹配原样移入 `_resolve_by_suffix_unique`；模块级 `load_relationships(..., *, datasource=None)` 透传 |
| `src/govio/cli/meta/parser.py` | `meta rel` 新增 `--datasource`（help：「指定数据源作用域，使 schema.table / 裸 table 可确定性解析」） |
| `src/govio/cli/meta/commands.py` | `cmd_rel` 用 `getattr(args, "datasource", None)` 取参（旧调用方 `Namespace` 无该属性也不破）并传给 `step_rel_export` |
| `src/govio/cli/meta/steps.py` | `step_rel_export(output, relationship_file, repo=None, datasource=None)`（向后兼容默认值）；新增 `_check_datasource_exists`（读 `Datasource` 帧校验，缺帧/不存在各给一条 stderr + False） |
| `tests/test_relationship.py` | 新增 7 用例：作用域两段式解析、裸表名作用域解析、内存内解析（文件字节不变）、跨源矛盾报错、作用域内 0 候选、作用域内多候选（候选只含本数据源）、无 `--datasource` 仍全局多候选 |
| `tests/test_meta_rel_datasource.py`（新增，7 用例） | CLI 层：不带 `--datasource` 多候选退 1 / `--datasource chocolate` / `--datasource other` 各导出各自那条 / 三段式与 `--datasource` 矛盾退 1 且 CSV 逐字节不变 / `--datasource nope` 报可用列表 / 缺 `Datasource.csv` fail-closed / 旧 `Namespace` 无 `datasource` 属性不破 |
| `docs/specs/cli.md` | `rel` 小节：参数表（`--file` / `--output` / `--datasource`）、解析顺序 a/b/c 表、新错误分支与退出码行、Step Functions 签名更新 |
| `docs/specs/metadata.md` | `RelationshipLoader` 构造签名 + 方法注释 + 新增「数据源作用域解析（`datasource` 非 None）」小节；拒绝原因口径加上「与 datasource 作用域矛盾」 |
| `skills/govio-meta/SKILL.md` | `meta rel` 前置条件小节改写：有数据源上下文时优先 `--datasource`（两段式确定性），并说明无 `--datasource` 仍是 Q1 全局后缀口径；命令速查示例改用 `--datasource mydb` |
| `docs/install.md` | Chocolate 流程补一条可选用法注释 + 示例（`--datasource chocolate`） |
| `docs/tasks/Q4-meta-rel-datasource/{progress.md,status.json}` | 本任务记录 |

## 测试

| 层 | 覆盖 | 判别性 |
|---|---|---|
| loader 单测 | 上表 7 条 | 把 `self.datasource` 强制置 None 后 **9 条**（loader 6 + CLI 3）变红，证明断言依赖作用域逻辑 |
| CLI 单测 | 上表 7 条 | 同上 |

## 验收（真实 CLI + 真实 chocolate DuckDB）

环境：`GOVIO_HOME=D:/Work/q4-e2e/home*`（隔离仓储），CLI 用 `uv run --no-sync govio-cli`。

① `--datasource chocolate` + 两段式 3 条关系 → 3 条成功导出，产物与三段式版本、
且与 `govio-map` 已有产物**逐字节一致**：

```
$ govio-cli meta meta --source duckdb --db ./data/chocolate.db --schemas chocolate \
    --datasource chocolate --output D:/Work/q4-e2e/out3
✓ 元数据已导出: 1 个数据源, 4 张表, 17 个字段            EXIT=0
$ govio-cli meta rel --file ./data/chocolate_relationships.json --output D:/Work/q4-e2e/out3
✓ RELATES_TO 已导出: 3 个关系 来自[./data/chocolate_relationships.json]   EXIT=0

$ govio-cli meta rel --file D:/Work/q4-e2e/rel_2seg.json \
    --output D:/Work/q4-e2e/out2 --datasource chocolate
该文件表引用未使用全限定名 <datasource>.<schema>.<table>，已在内存中补全 6 处（如
chocolate.fact_sales → chocolate.chocolate.fact_sales、chocolate.dim_product → chocolate.chocolate.dim_product、
chocolate.fact_sales → chocolate.chocolate.fact_sales、…），建议直接改写文件
✓ RELATES_TO 已导出: 3 个关系 来自[D:/Work/q4-e2e/rel_2seg.json]         EXIT=0

$ cmp out2/RELATES_TO.csv out3/RELATES_TO.csv                       → IDENTICAL
$ cmp out2/RELATES_TO.csv /d/Work/gov-io/govio-map/data/meta/RELATES_TO.csv → IDENTICAL
```

② 多数据源 fixture（`chocolate.chocolate.fact_sales` 与 `other.chocolate.fact_sales` 同
`schema.table`）：

```
# (2a) 不带 --datasource
$ govio-cli meta rel --file D:/Work/q4-e2e/rel_two.json --output D:/Work/q4-e2e/multi
❌ 关系文件校验失败（存在无法解析的表引用，或没有有效关系），未导出 RELATES_TO.csv
   - 关系 0 source: 表 'chocolate.fact_sales' 有 2 个候选（chocolate.chocolate.fact_sales、other.chocolate.fact_sales），请写全限定名避免歧义
   - 关系 0 target: 表 'chocolate.dim_product' 有 2 个候选（chocolate.chocolate.dim_product、other.chocolate.dim_product），请写全限定名避免歧义
EXIT=1      # 无 RELATES_TO.csv

# (2b) --datasource chocolate
$ govio-cli meta rel ... --datasource chocolate
✓ RELATES_TO 已导出: 1 个关系 来自[D:/Work/q4-e2e/rel_two.json]          EXIT=0
:START_ID(PhysicalTable),:END_ID(PhysicalTable),...
PT1,PT2,many_to_one,两段式引用,product_id,product_id

# (2c) --datasource other
$ govio-cli meta rel ... --datasource other
✓ RELATES_TO 已导出: 1 个关系 来自[D:/Work/q4-e2e/rel_two.json]          EXIT=0
PT3,PT4,many_to_one,两段式引用,product_id,product_id
```

③ 三段式引用与 `--datasource` 矛盾：

```
$ govio-cli meta rel --file D:/Work/q4-e2e/rel_three.json \
    --output D:/Work/q4-e2e/multi_conflict --datasource other
❌ 关系文件校验失败（存在无法解析的表引用，或没有有效关系），未导出 RELATES_TO.csv
   - 关系 0 source: 表 'chocolate.chocolate.fact_sales' 属于数据源 'chocolate'，与 --datasource 'other' 不一致；请改用属于 'other' 的表，或把 --datasource 改为 'chocolate'
   - 关系 0 target: 表 'chocolate.chocolate.dim_product' 属于数据源 'chocolate'，与 --datasource 'other' 不一致；请改用属于 'other' 的表，或把 --datasource 改为 'chocolate'
EXIT=1
CSV md5 before=e31d319e9a07d8543ac7abfd1ade276a after=e31d319e9a07d8543ac7abfd1ade276a → 逐字节不变
```

④ 数据源不存在：

```
$ govio-cli meta rel ... --datasource nope
❌ 数据源 'nope' 不存在（可用: chocolate、other）
EXIT=1      # CSV 仍逐字节不变
```

补充（作用域内 0 候选文案）：

```
$ govio-cli meta rel --file D:/Work/q4-e2e/rel_missing.json \
    --output D:/Work/q4-e2e/multi_missing --datasource chocolate
❌ 关系文件校验失败（存在无法解析的表引用，或没有有效关系），未导出 RELATES_TO.csv
   - 关系 0 source: 表 'chocolate.nothing' 在数据源 'chocolate' 内不存在（无候选）；表引用必须是 <datasource>.<schema>.<table>（例：chocolate.chocolate.fact_sales）（数据源 'chocolate' 下的表可用 govio-cli meta schema relationship 或 PhysicalTable.csv 查看）
EXIT=1
```

⑤ Q1 回归：`uv run --no-sync -m pytest tests/test_relationship.py tests/test_meta_rel_graph_compat.py -q`
→ **32 passed**。

## 门禁

```
uv run --no-sync ruff check .            → All checks passed!
uv run --no-sync ruff format --check .   → 146 files already formatted
uv run --no-sync lint-imports            → Contracts: 5 kept, 0 broken.
uv run --no-sync -m pytest tests/ -q     → 1045 passed, 41 skipped（基线 1031/41，+14）
```

## 授权与边界

- 派单未逐字规定「`--output` 目录没有 `Datasource.csv` 时怎么办」：选择 **fail-closed**
  （报错退 1），因为静默降级成全局解析正好抹掉 `--datasource` 要消除的不确定性，
  与「跨源矛盾必须报错而不是静默」同一原则。已在 `docs/specs/cli.md` 退出码表写明。
- 未新增 `--datasource` 之外的任何 flag，未改 `meta metric` / `meta meta` 的解析路径。
- 未 push / 未开 PR / 未升版 / 未改 `docs/task-plan.json` / 未提交 `pyproject.toml`、`uv.lock`。
