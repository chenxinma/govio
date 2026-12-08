# A6 B′ 三处重复收敛 — progress

## 目标

round8 brief §A6：表达式归一单点、约束单点（report_ym 强制过滤）、type 词汇归一。
纯去重、零新契约面；golden SQL 逐字节锁定；caliber 现有用例全绿；三门禁 + lint-imports 全绿。

## 三个子项与提交

| 子项 | 提交 | 内容 |
|---|---|---|
| 基线 | `8545201` | FRD + design + `tests/test_sql_builder_golden.py`（重构前输出逐字节锁定，7 用例） |
| 1 表达式归一单点 | `fcb89b1` | 根级 `src/govio/exprnorm.py`：`canonical_expr`（自 caliber 迁出，含 `_strip_display_wrapper`/`_DISPLAY_WRAP_RE`/`_QUALIFIER_RE`/`_CAST_SUFFIX_RE`）+ `resolve_formula_refs`（自 `sql_builder._resolve_formula` 迁出）；caliber 与 sql_builder 各调一处；顺删 `_find_source_cte` 死参数 `tables` |
| 2 约束单点 | `19edc4b` | 根级 `src/govio/metric_rules.py`：`MUST_FILTER_TIME_COLUMNS`/`DEFAULT_TIME_COLUMN` 单一声明；`sql_builder._check_report_ym_required` 与 `MetricInfo.time_column` 默认值读声明；caliber `_compare_time_scope` 无窗口分支读同一声明（对时间列有显式范围过滤即视为已限定时间范围）；顺删 `_build_where_conditions` 死分支与死参数 |
| 3 type 词汇归一 | `eddd627` | `metric_rules.parse_metric_type` 双向映射（原子/atomic、派生/derived → 内部统一 `atomic`/`derived`，锚定 metric_schema.json enum，schema 文件不动）；`build_metric_sql` 判定与 `MetricInfo.__post_init__` 同源；query.json 中文值契约不变，错误文案逐字节不变 |

## 改动文件

- `src/govio/exprnorm.py`（新增，根级共享模块）
- `src/govio/metric_rules.py`（新增，根级共享模块）
- `src/govio/core/sql_builder.py`、`src/govio/metadata/caliber.py`
- `tests/test_sql_builder_golden.py`（新增 golden 7 例）、`tests/test_sql_builder.py`（+2 例：英文词汇接受、MetricInfo 归一）
- `tests/test_caliber_compare.py`、`tests/test_caliber_dimension_compare.py`（import/注释随迁，见下）
- `docs/tasks/A6-sql-dedup/`（FRD/design/progress/status）

未动：`src/govio/cli/sql.py`（无需改动）、`src/govio/metadata/metric_schema.json`、`src/govio/metadata/metric.py`、docs/specs/。

## 验证

| 门禁 | 结果 |
|---|---|
| `uv run --no-sync ruff check .` | 全绿 |
| `uv run --no-sync ruff format --check .` | 全绿（曾跑 `ruff format .` 修 3 个改动文件的格式） |
| `uv run --no-sync pytest tests/` | 649 passed, 18 skipped（integration 默认 skip） |
| `uv run --no-sync lint-imports` | 5 kept, 0 broken（无 core↔metadata 新边） |
| golden 重构前后 | `tests/test_sql_builder_golden.py` 7 例先在重构前实现上取基线（commit `8545201`）后全程绿 |

`tests/test_caliber_*` 断言零改动全绿（111 例）。测试文件改动两处（brief「确需改必须说明理由」）：

1. `test_caliber_compare.py`：`_canonical_expr` 归一行为用例随函数迁至 `govio.exprnorm`，仅改 import 来源与函数名拼写，**断言零改动**（原名字在 caliber 已无定义）。
2. `test_caliber_dimension_compare.py`：注释中 `_canonical_expr` 字样更新为新路径，纯注释。

## 前后行数对比

| 范围 | 前（259cc3b） | 后 | Δ |
|---|---|---|---|
| caliber.py + sql_builder.py（去重目标文件） | 1724 | 1687 | **−37** |
| 新增根级共享模块 exprnorm.py + metric_rules.py | 0 | 128 | +128 |
| src/ 全量（git diff --stat） | — | — | **+91**（+191/−100） |

**净行数为负未达成（src/ 口径 +91；目标文件口径 −37）**。根因是实测偏差（见 FRD「实测偏差」）：
`_canonical_expr` 与 `_resolve_formula` 之间**不存在逐字重复代码**（一个剥限定、一个加限定），
合一为单函数必然改变输出或判定，故去重收益体现为「单点化/声明化」而非行数删除；新增的 128 行
主体是两个共享模块的迁移代码（≈55 行自 caliber 迁出，净 0）与中文 docstring/声明。
目标文件口径的负增长来自死代码清理（`_resolve_formula` 私有副本、`_build_where_conditions`
死分支与死参数、`_find_source_cte` 死参数）。若 review 要求 src/ 口径转负，唯一剩余手段是删除
未被引用的 `QueryRequest`（8 行）——brief 把 `MetricInfo` 列为工作目标（修而非删），同族的
`QueryRequest` 未获删除授权，故保留，未擅自扩权。

## 实测偏差与 review 裁定点

1. **子项 1 形态**：「一个共享 helper」落为「一个共享模块、两个 helper、两处调用」（`canonical_expr`
   ← caliber、`resolve_formula_refs` ← sql_builder）。合一为单函数会改变行为，违反 golden 逐字节锁定。
2. **子项 2 caliber 接线（重点裁定点）**：caliber 原无 report_ym 语义，其 time_scope 期望只认
   INTERVAL 式时间窗；而 `sql build` 契约下时间范围由 `report_ym` 过滤表达（filters 示例即如此），
   这就是「两处各自推断」的实证。接线后：SQL 对 `MUST_FILTER_TIME_COLUMNS` 列存在显式范围过滤
   （= / IN / BETWEEN / 比较算子）时，「SQL 未见明确时间窗限定」未知项不再产出。
   **输出影响仅限**「定义有时间窗期望 + SQL 无 INTERVAL 窗口 + SQL 有 report_ym 类过滤」输入
   （unknown → 无差异）；`test_caliber_*` 现有用例零改动全绿（现有用例 SQL 均无 report_ym 过滤）。
   若 review 裁定违反全局约束③（CLI 输出逐字节不变），回落方案 A：删掉 `_compare_time_scope` 中
   `_has_mandatory_time_filter` 分支即恢复原输出，声明抽取（子项 2 主体）不受影响。
   **整合者裁定（合并时落地）**：**回落方案 A 已执行**。理由：① 全局约束③为简报硬底线，A6 不在
   D1 breaking 清单（仅 A2/A7 攫 0.9.0），该接线属未声明的行为变更；② 语义上把「存疑 unknown」
   变「无差异」削弱 caliber 不误报哲学（`report_ym = 202401` 月度过滤不等于 N 天时间窗，无法
   验证时诚实信号是 unknown）；③ brief 前提「caliber 的 time_scope 推断可去重」实测不成立
   （caliber 原无 report_ym 语义），共享声明单点化在 `sql_builder._check_report_ym_required`
   与 `MetricInfo.time_column` 两处已成立。已删除 `_TIME_RANGE_OPS`/`_has_mandatory_time_filter`
   与 caliber 的 `MUST_FILTER_TIME_COLUMNS` import，caliber 输出恢复逐字节原状。
   「caliber time_scope 与 report_ym 声明语义对齐」作为行为修复候选记入待整合者同步，由 owner
   决定是否未来作为 breaking 项发版。
3. **MetricInfo/QueryRequest 为死代码**（仓库内无调用方）；按 brief 保留并修 MetricInfo.type
   （现构造即归一：`type="原子"` → `.type == "atomic"`），QueryRequest 未动。

## 待整合者同步（docs/specs/ 禁改，过时描述如下）

- `docs/specs/core.md`：Metric Types 表只列 `原子 (Atomic)/派生 (Derived)`——query.json 现在
  双向接受 `atomic`/`derived`，parse 层归一为 `atomic`/`derived`；`report_ym` 强制过滤规则的
  硬编码描述应改述为「读 `govio.metric_rules.MUST_FILTER_TIME_COLUMNS` 声明」；
  `MetricInfo.time_column` 默认值同源。
- `docs/specs/data-model.md`（若有 Metric type 词汇描述）：内部统一词表为 `atomic`/`derived`
  （锚定 metric_schema.json），中文为 query.json 兼容值。
- caliber `sql caliber` 输出在上述裁定点 2 的输入形态下有差异（详见 design.md §2）。
