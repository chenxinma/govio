# Q1 meta rel 表引用严格校验 — progress.md

## 目标

消除 `meta rel` 的假成功：表引用错误要么可自愈（唯一后缀补全）、要么明确报错退出非零；
0 条有效关系不再落一份只含表头的 `RELATES_TO.csv`（静默抹除既有边）。同时把
「表引用必须是 `<datasource>.<schema>.<table>`」写进 skills / specs，并补齐两份 JSON Schema
「文档写了、schema 没强约束」的四处约束。

依据：`docs/task-plan.json` round11 Q1（含 owner 2026-12-26 拍板四项口径）+
父代理对两处任务书内部冲突的裁决（见下文「实现方裁决」）。

## 取证（改前行为）

- 会话 01a2b23c：两段式 `chocolate.fact_sales` 全被 `logger.warning` 跳过后，CLI 仍打印
  `✓ RELATES_TO 已导出: 0 个关系` 并退出 0；`step_rel_export` 在 0 关系时仍
  `repo.apply(repo.diff({"RELATES_TO": 空 df})) + repo.export_csv(output)`，仓储快照把
  `RELATES_TO` 键删光后导出一份仅表头的空表 = **静默抹除既有边**（不是「现状行为」，是缺陷）。
- 探针：两段式 `PhysicalTable` 能通过 `relationship_schema.json`（仅 `minLength: 1`）；
  derived 带 `source_tables` PASS；atomic `source_tables: []` PASS；`effective_from: "not-a-date"`
  PASS（`jsonschema.validate` 未传 `format_checker`，draft-07 下 `format` 仅作注解）。

## 改动清单

| 文件 | 改动 |
|---|---|
| `src/govio/metadata/relationship.py` | 新增 `RelationshipValidationError(reasons: list[str])`；`_validate_table_exists(table_name, context) -> str \| None`（精确命中 → 唯一后缀补全，日志记映射并累计 `_autocompletions`；0/多候选累计 `_rejections`，候选列最多 10 个 + `…`，reason 含全限定名指引）；`_normalize_table_refs()` 在 schema 校验前做内存内归一（不回写用户文件）；`validate_table_and_columns` 用补全后的全限定名校验列/解析 ID；`load_relationships()` 0 关系抛异常（原空 DataFrame 兜底删除）；`_validate_schema` 传 `FormatChecker` |
| `src/govio/cli/meta/steps.py` | `step_rel_export(...) -> bool`；捕获 `RelationshipValidationError` → stderr `❌ 关系文件校验失败（存在无法解析的表引用，或没有有效关系），未导出 RELATES_TO.csv`（评审处置后成因中性） + 最多 5 条原因（`MAX_REPORTED_REASONS`，超出打 `…共 N 条`）→ `return False`，**不调用 `repo.apply` / `repo.export_csv`**；既有 ❌ 分支统一 `return False`（改走 stderr，与 metric/others 一致） |
| `src/govio/cli/meta/commands.py` | `cmd_rel`：`if not step_rel_export(...): sys.exit(1)`；成功文案逐字节不变 |
| `src/govio/metadata/relationship_schema.json` | `table_ref.PhysicalTable` 增 `pattern: "^[^.]+\\.[^.]+\\.[^.]+$"` |
| `src/govio/metadata/metric_schema.json` | `source_table.full_table_name` 同 pattern；`allOf` 的 `type=atomic` then 增 `source_tables.minItems: 1`；`type=derived` then 增 `not: {required: ["source_tables"]}` |
| `src/govio/metadata/metric.py` | `_validate_schema` 传 `jsonschema.FormatChecker()`（`effective_from` 的 `format: date` 生效） |
| `tests/test_relationship.py` | 新增唯一后缀补全（两段式/裸表名）、补全日志+汇总提示、文件不被改写、歧义多候选、0 候选、候选截断、4 段可读报错、schema 侧两段式被拒/三段式 PASS；原「裸表名 nonexistent → 空 DataFrame」用例改为断言 `RelationshipValidationError` 与原因文案 |
| `tests/test_meta_rel_graph_compat.py` | `test_rel_export_empty_result_keeps_endpoint_header` 改名改写为 `test_rel_export_zero_relationships_leaves_csv_untouched`（预置既有 CSV → `step_rel_export` 返回 False → 逐字节不变、无 ✓、❌ 与原因可见）+ `..._creates_no_csv`（文件不存在则不被创建）+ `test_cmd_rel_zero_relationships_exits_1`（`SystemExit` 码 1、无 ✓、CSV 不变） |
| `tests/test_metric_loader.py` | 负向：两段式 `full_table_name` 被拒 / derived 带 `source_tables` 被拒 / atomic `source_tables: []` 被拒 / `effective_from` 非法日期被拒；正向：合法日期通过 |
| `tests/test_sample_data_schema.py`（新增） | 5 份入仓样例逐份走**真实加载路径**（`MetricLoader` / `load_relationships`，夹具按文件自身引用合成 PT/Col）断言 PASS |
| `tests/test_graphmodel_golden.py` / `tests/test_meta_export_ids.py` / `tests/golden/graphmodel/**` | 夹具 `dm.orders` / `dm.customers` → `billing.dm.orders` / `billing.dm.customers`（三段式），golden 用 `GOVIO_GOLDEN_REGEN=1` 重捕获：**diff 仅 node_id 与 full_table_name** 两类列，其余断言/字节不变 |
| `skills/govio-meta/SKILL.md` | 新增「`meta rel` 前置条件与失败语义」小节（全限定名 / 唯一后缀补全 / 歧义与未命中退出非零 / 0 关系即失败且不动既有 CSV / `--output` 需已含 PT.csv+Col.csv），命令速查注释同步 |
| `docs/specs/cli.md` | 新增「`rel` Subcommand（表引用、退出码、0 关系不动 CSV）」：前置条件、补全与候选报错语义、退出码契约表（0/1 各分支）、0 关系不动 CSV 的不变式；`step_rel_export -> bool`；CSV 兼容段改为「0 条有效关系时不写盘」 |
| `docs/specs/metadata.md` | RelationshipLoader 方法与补全/校验行为（含「schema 严格 + CLI 宽容」分工表）；`RelationshipValidationError` 语义；Metric/Relationship Schema 小节补 pattern、derived 禁 `source_tables`、atomic `minItems`、`FormatChecker` 口径 |
| `docs/semantic-layer.md` | 约束规则表增「强制点」列：标出哪些由 `metric_schema.json` 强制、DAG 无环由 `MetricLoader._validate_semantics` 强制、全限定名 pattern、`effective_from` format |
| `docs/install.md` | chocolate 示例 `meta rel` 处补全限定名要求与补全/失败语义 |

## Schema 收紧四项（处置）

| # | 约束 | schema 落点 | 负向用例 |
|---|---|---|---|
| 1 | 表引用必须三段式 | `relationship_schema.json` `table_ref.PhysicalTable.pattern` + `metric_schema.json` `source_table.full_table_name.pattern` | `test_two_segment_table_ref_rejected_by_schema`、`test_two_segment_full_table_name_rejected` |
| 2 | derived 禁 `source_tables` | `metric_schema.json` `allOf[derived].then.not` | `test_derived_metric_with_source_tables_rejected` |
| 3 | atomic `source_tables` 非空 | `metric_schema.json` `allOf[atomic].then.properties.source_tables.minItems: 1` | `test_atomic_metric_empty_source_tables_rejected` |
| 4 | `effective_from` 为日期 | `metric.py` / `relationship.py` 传 `jsonschema.FormatChecker()` | `test_invalid_effective_from_rejected` |

## 样例数据映射（`data/` 不入仓，`.gitignore` 第 13 行 `/data/`）

| 文件 | 处置 | 依据 |
|---|---|---|
| `data/metrics_sales_compass.json` | 8 处 `"full_table_name": "dws.<table>"` → `"sales_compass.dws.<table>"` | 父代理裁决（销售罗盘示例数据源名 `sales_compass`） |
| `data/metrics_sales_compass.json`（`opp_forecast_amt`） | 原 `source_tables: []`（业务说明「手工输入」）与新 `atomic minItems: 1` 冲突；因该指标被 3 条 derived 的 `derived_from` 引用、删条目会破坏 DAG，按父代理裁决 2 补**合成样例来源表** `sales_compass.dws.opportunity_forecast_monthly`（columns：`opp_forecast_amt` role=measure、`ym` role=dimension_ref），`source_layer` 保持 DWS | 属示例数据补全，非产品能力变更 |
| `data/chocolate_relationships.json` / `.normalized` | 已是三段式，实测 PASS 新 schema（真实 `load_relationships` 路径，3 条边） | 无需改动 |
| `data/chocolate_metrics.json` / `.normalized` | 已是三段式，derived 条目本就没有 `source_tables` 键 → PASS（真实 `MetricLoader` 路径，4 atomic + 2 derived） | 无需改动 |
| `data/chocolate.zip` 内 `chocolate_relationships.json` / `chocolate_metrics.json` | zip 内条目与磁盘同名文件逐字节一致且分别 PASS 新 schema → **无需替换** | 实测 `zip==disk` 与 schema 校验 PASS |

## 验证命令与真实结果

```bash
uv run python -m ruff check src/ tests/            # All checks passed!
uv run python -m ruff format --check src/ tests/   # 134 files already formatted
uv run python -m pytest tests/ -q                  # 966 passed, 37 skipped（基线 945 passed/37 skipped → +21）
# CI 同款（全仓 + 架构契约）
uv run python -m ruff check .                      # All checks passed!
uv run python -m ruff format --check .             # 139 files already formatted
uv run lint-imports                                # Contracts: 5 kept, 0 broken
```

> 说明：`uv run pytest ...` 在本机 shell 下报 `Failed to canonicalize script path`（与本次改动无关，
> 既有环境问题），故统一用 `uv run python -m <tool>` 跑同一套门禁。

### 端到端复跑（真实 CLI，临时目录 `%TEMP%/q1-e2e/out`）

```bash
# 1) 元数据（chocolate 实际 schema = chocolate）
uv run python -m govio.cli meta meta --source duckdb --db data/chocolate.db \
  --schemas chocolate --datasource chocolate --output <tmp>/out
# ✓ 元数据已导出: 4 个数据源, 13 张表, 116 个字段   （复用 ~/.govio 仓储会话状态，与 govio-map/data/meta 同口径）

# 2) 三段式关系文件
uv run python -m govio.cli meta rel --file data/chocolate_relationships.json --output <tmp>/out
# ✓ RELATES_TO 已导出: 3 个关系 来自[data/chocolate_relationships.json]
# md5 eb06f844290dec5fc8f1d3857d637e4a  == D:/Work/gov-io/govio-map/data/meta/RELATES_TO.csv
# cmp → BYTE-IDENTICAL

# 3) 两段式临时 JSON（chocolate.fact_sales 等 6 处引用）
# 该文件表引用未使用全限定名 <datasource>.<schema>.<table>，已在内存中补全 6 处（如 chocolate.fact_sales → chocolate.chocolate.fact_sales、…），建议直接改写文件
# ✓ RELATES_TO 已导出: 3 个关系 来自[.../two-segment.json]
# md5 eb06f844290dec5fc8f1d3857d637e4a  cmp → BYTE-IDENTICAL（与三段式文件导出一致）

# 4) 全不匹配临时 JSON（chocolate.choclate.fact_sales 拼错）
# ❌ 关系文件校验失败（存在无法解析的表引用，或没有有效关系），未导出 RELATES_TO.csv
#    - 关系 0 source: 表 'chocolate.choclate.fact_sales' 在 PhysicalTable 中没有任何后缀匹配；表引用必须是 <datasource>.<schema>.<table>（例：chocolate.chocolate.fact_sales）；现有全限定表名可用 govio-cli meta schema relationship 或 PhysicalTable.csv 查看
# rc=1；RELATES_TO.csv md5 前后均为 eb06f844290dec5fc8f1d3857d637e4a、行数均为 4 → 逐字节不变
```

## 实现方裁决（父代理已确认）

1. **顺序：先补全/归一，再 schema 校验**。若反过来，两段式输入在 schema 阶段就被 `pattern`
   拒掉、补全永远不触发（任务书 C1 与 A2/E2E-3 的冲突）。补全严格限于内存、不回写用户文件；
   pattern 保持不变作为对外契约（`meta schema relationship` 输出 / 外部校验器），并保留两侧语义
   测试：CLI 侧两段式补全成功、schema 侧两段式被拒（分工写进 `docs/specs/metadata.md`）。
2. **任一表引用无法解析 → 整份文件失败**（`RelationshipValidationError`）。原因：未解析的表名
   不可能满足 `pattern`，若“只跳过该条”就会退化成裸 `jsonschema` 报错（父代理要求可读报错），
   同时避免“部分成功”再次掩盖输入错误。CLI 层据此以退出码 1 收场且不动 CSV；列/结构层面的
   拒绝仍按逐条跳过（全部失败才 0 关系报错）。
3. 成功且有补全时额外打一条汇总告警「建议直接改写文件」（逐条映射：裸表名 warning、两段式 info，
   与任务书一致）。

## 评审处置（round11 Q1 评审 9 项，父代理已裁决）

| # | 评审项 | 处置 | 落点 |
|---|---|---|---|
| 1 | P2 文案误导：旧 ❌ 句同时覆盖「真的 0 有效关系」与「任一表引用无法解析导致整份失败」，读者会误以为所有引用都错 | **已修**：改成因中性文案 `❌ 关系文件校验失败（存在无法解析的表引用，或没有有效关系），未导出 RELATES_TO.csv`；退出码表拆成两行，各自写准输出（前者附候选列表原因，后者附最多 5 条原因并说明成因看原因行），删掉「stderr 同上 ❌ 行」的自我引用 | `steps.py`、`docs/specs/cli.md`、`skills/govio-meta/SKILL.md`、`tests/test_meta_rel_graph_compat.py`（3 处旧文案断言同步） |
| 2 | P2 缺口测试：`cli.md` 已承诺「任一表引用无法解析，即使其它关系有效」退 1，但无用例覆盖「N 条有效 + 1 条表名错」 | **已修**：新增 3 条关系（2 有效 + 1 条 schema 名拼错 `local.mian.a`）用例——`step_rel_export` 返回 False、既有 RELATES_TO.csv 逐字节不变、无 ✓、原因是那一行；另补 CLI 层退出码 1 用例（不重复既有 0 关系的 cmd_rel 用例） | `tests/test_meta_rel_graph_compat.py`（`test_rel_export_one_unresolved_ref_fails_whole_file`、`test_cmd_rel_one_unresolved_ref_exits_1`） |
| 3 | P2 过时措辞：`_validate_table_exists` 的 warning 末尾「跳过」与实际行为（整份文件失败）矛盾 | **已修**：改为「无法解析为全限定表名（整份文件失败）」，实测终端可见 | `src/govio/metadata/relationship.py` |
| 4 | P2 schema 假阳性：metric `allOf` 两个 `if` 缺 `required: ["type"]`，缺 `type` 的对象两个 `if` 都空过 → derived 的 `then.not` 抛出 `should not be valid under {'required': ['source_tables']}`，掩盖真实缺陷 | **已修**：两个 `if` 各补 `required: ["type"]`；缺 `type` 现在只报 `'type' is a required property`（实测确认不含 `source_tables`） | `metric_schema.json`、`tests/test_metric_loader.py`（`test_missing_type_reports_type_not_source_tables`） |
| 5 | P2 指标侧无指引：metric `pattern` 失败直接透出英文 jsonschema dump，`metadata.md` 只写了关系侧的宽容/严格分工 | **仅文档**（父代理裁决：nonGoals 明确本轮不改指标校验/补全，`metric.py` 报错包装不动）：`metadata.md` Metric Schema 小节补「指标侧不做后缀补全」对照段 | `docs/specs/metadata.md` |
| 6 | P2 未文档化：`effective_from: ""` 经 `FormatChecker` 是硬失败（导出的 CSV 空单元格手抄成空串是现实路径） | **已修（文档）**：`effective_from` 说明补「空串同样非法，未取值请写 `null`」，保留 `type: ["string","null"]` + `format: date` 口径 | `docs/specs/metadata.md` |
| 7 | P2 补全映射不可见：`meta` 命令未配 logging，逐条 `logger.info` 写不进任何地方；用户只见「已在内存中补全 N 处」却不知补了什么 | **已修**：汇总 warning 在 N 之后附最多 3 条映射示例（`MAX_LISTED_MAPPINGS`，超出 `、…` 收尾）；SKILL/cli/metadata 表述改为「逐条走 `logger.info`、CLI 默认不输出，成功时汇总告警示例 3 条」；测试断言汇总告警含 `如 schema.table1 → db.schema.table1` | `relationship.py`、`skills/govio-meta/SKILL.md`、`docs/specs/cli.md`、`docs/specs/metadata.md`、`tests/test_relationship.py` |
| 8 | P2 文档限制：`pattern` 三段式使「表名 / schema 名含点」的表（4 段以上 `full_table_name`）既无法精确引用，也可能被后缀匹配补全成 4 段后死于英文 pattern 报错 | **已修（文档）**：Relationship Schema 小节加「已知限制」一行 | `docs/specs/metadata.md` |
| 9 | minor（父代理授权越界）：`RelationshipValidationError` 是文档化的公开退出异常，但 `govio.metadata.__init__` 未导出，`govio.metadata.RelationshipValidationError` 抛 AttributeError | **已修**：`__all__` 与 `_LAZY_ATTRS` 照现有条目加两行；`test_lazy_imports.py` 的公开 API import 断言补该名 | `src/govio/metadata/__init__.py`、`tests/test_lazy_imports.py` |

**明确不修项**：

- metric 侧报错包装（把 jsonschema 英文 dump 中文化）：nonGoals 明确本轮不改指标校验/补全逻辑，只补文档（第 5 项）。
- case-only 列名不匹配的 `logger.info` 文案：大小写敏感是存量口径（`_validate_column_exists` 先精确后 lowercase 匹配，命中即按实际列名归一），不改。
- 父代理已核实「未验证项」无越界：本轮未触碰 `parser.py` / `graph_ops.py` / `graph/*` / `import_report.py`、未改动 `pyproject.toml` / `uv.lock`、golden 文件 diff 仍仅 node_id 与 `full_table_name`。

### 评审处置后语义复跑（真实 CLI，临时目录 `D:/Work/gov-io/q1-review-tmp`，output 为 `govio-map/data/meta` 拷贝）

```bash
# A) 3 条关系里第 3 条表名拼错（chocolate.choclate.fact_sales）
uv run --no-sync python -m govio.cli meta rel --file <tmp>/bad.json --output <tmp>/out
# 关系 2 source: 表 'chocolate.choclate.fact_sales' 无法解析为全限定表名（整份文件失败）
# ❌ 关系文件校验失败（存在无法解析的表引用，或没有有效关系），未导出 RELATES_TO.csv
#    - 关系 2 source: 表 'chocolate.choclate.fact_sales' 在 PhysicalTable 中没有任何后缀匹配；表引用必须是 <datasource>.<schema>.<table>（例：chocolate.chocolate.fact_sales）；现有全限定表名可用 govio-cli meta schema relationship 或 PhysicalTable.csv 查看
# rc=1；RELATES_TO.csv md5 前后均 eb06f844290dec5fc8f1d3857d637e4a、行数均 4 → 逐字节不变

# B) 正常三段式文件
uv run --no-sync python -m govio.cli meta rel --file data/chocolate_relationships.json --output <tmp>/out2
# ✓ RELATES_TO 已导出: 3 个关系 来自[data/chocolate_relationships.json]
# cmp <tmp>/out2/RELATES_TO.csv govio-map/data/meta/RELATES_TO.csv → BYTE-IDENTICAL（同 md5 eb06f844…）

# C) 两段式文件（验证第 7 项的映射示例）
uv run --no-sync python -m govio.cli meta rel --file <tmp>/two-segment.json --output <tmp>/out3
# 该文件表引用未使用全限定名 <datasource>.<schema>.<table>，已在内存中补全 6 处（如 chocolate.fact_sales → chocolate.chocolate.fact_sales、chocolate.dim_product → chocolate.chocolate.dim_product、chocolate.fact_sales → chocolate.chocolate.fact_sales、…），建议直接改写文件
# ✓ RELATES_TO 已导出: 3 个关系 来自[.../two-segment.json]
# cmp <tmp>/out3/RELATES_TO.csv govio-map/data/meta/RELATES_TO.csv → BYTE-IDENTICAL
```

评审处置后门禁：`ruff check src/ tests/` All checks passed、`ruff format --check src/ tests/` 134 files already formatted、
`python -m pytest tests/ -q` **969 passed, 37 skipped**（基线 966/37，+3：两例整份失败 + 一例 metric 缺 type）。

## 遗留问题 / 观察

- `data/` 被 `.gitignore` 忽略 → 样例对齐只在本地生效；`tests/test_sample_data_schema.py` 在
  无 `data/` 的环境（CI）自动 skip，PASS 证据以本文件的实测输出为准。
- CLI 未配置 `logging`（`meta` 命令无 `basicConfig`），因此两段式补全的逐条映射（`info`）在终端
  不可见；评审处置后汇总 `warning` 附最多 3 条映射示例（够定位补了什么），但仍不是逐条全量可见——
  若要求逐条可见需给 CLI 加日志配置（超出本轮 ownFiles 范围，未做）。
- `opp_forecast_amt` 属「手工输入 / 无源表」指标，本轮为满足 atomic `minItems: 1` 补了合成来源表；
  若将来真要支持该类指标，应另立 `type` 或单独立项放宽规则（本轮 nonGoals 不动 schema 根结构与
  type 词汇）。
- `tests/golden/graphmodel/**` 已按新夹具重捕获（`GOVIO_GOLDEN_REGEN=1`），diff 仅限 node_id 与
  `full_table_name` 两列；如后续再改夹具必须重跑同一条命令，否则字节比对会红。
