# design — A6 B′ 三处重复收敛

零行为变更优先级：golden SQL 逐字节锁定 > test_caliber_* 全绿 > 净行数为负。所有共享件落**根级模块**
（`govio/errors.py`、`govio/fsutil.py` 先例），满足 A1 import-linter 契约（core↛metadata、metadata↛core/graph）。

## 1. 表达式归一单点 — `src/govio/exprnorm.py`

- `canonical_expr(expr) -> str`：表达式规范化（剥展示包装 ROUND/CAST/`::t` → 去表/库限定 → 压空白 →
  小写）。实现自 `caliber._canonical_expr` 及其私有助手（`_strip_display_wrapper`、`_DISPLAY_WRAP_RE`、
  `_QUALIFIER_RE`、`_CAST_SUFFIX_RE`）**原样迁移**，caliber 改为 import。
- `resolve_formula_refs(formula, codes, alias="t") -> str`：公式中指标引用补别名限定
  （`code` → `t.code`）。实现自 `sql_builder._resolve_formula` 原样迁移，sql_builder 调用。
- 形态说明（实测约束）：两函数无逐字重复逻辑（一个剥限定、一个加限定），合一为单函数必然改变
  `build_metric_sql` 输出或 caliber 判定；因此「单点」收敛为**一个根级模块、两个共享 helper、
  caliber 与 sql_builder 各调一处**，删除两文件各自的私有副本。

## 2. 约束单点 — `src/govio/metric_rules.py`

- 声明（唯一出处）：
  - `DEFAULT_TIME_COLUMN = "report_ym"`：指标默认时间列（拉链表）。
  - `MUST_FILTER_TIME_COLUMNS = frozenset({"report_ym"})`：必须过滤的时间列——拉链表不同时期数据
    不可合并。
- `sql_builder` 侧：`MetricInfo.time_column` 默认值与 `_check_report_ym_required` 判定
  （`time_col == "report_ym"` 字面量 ×2）读该声明。
- `caliber` 侧（time_scope 期望接线）：`_compare_time_scope` 在「定义有时间窗期望、SQL 未见
  INTERVAL 式时间窗」分支增加同源判定——SQL 对 `MUST_FILTER_TIME_COLUMNS` 列存在显式过滤
  （既有 `facts.dim_predicates` 中 column 命中且 op 为等值/集合/范围类算子
  （`= / IN / BETWEEN / > / >= / < / <=`））时视为已显式限定
  时间范围，不再产出「SQL 未见明确时间窗限定」未知项。语义：`sql build` 契约里 report_ym 过滤就是
  时间范围控制（filters 示例 `{"report_ym": "202605"}`），caliber 原先只认 INTERVAL 窗口是另一套
  推断；接线后两处读同一声明。
  **输出影响（review 裁定点）**：仅影响「有时间窗期望 + SQL 无 INTERVAL 窗口 + SQL 有 report_ym 类
  过滤」的输入（unknown → 无差异）；`tests/test_caliber_*` 现有用例零改动全绿（现有用例 SQL 均无
  report_ym 过滤）。若 review 坚持逐字节零输出变化，删除该分支改动即回落为纯声明抽取（备选 A）。

## 3. type 词汇归一 — `src/govio/metric_rules.py` + `sql_builder`

- 词汇锚定 `metric_schema.json` enum：内部统一为 `"atomic"`/`"derived"`（schema 是词汇多数派：
  metric.py/assets_generator/graph 均用英文，且 schema 文件不动）。
- `parse_metric_type(value)`：parse 层双向映射——`原子/atomic → "atomic"`、`派生/derived → "derived"`，
  其余值返回原样（由既有校验报错，错误文案逐字节不变：`指标类型必须为'原子'或'派生'`）。
- 接线：
  - `build_metric_sql` 入口（query.json dict 解析层）归一 `type` 后内部判定用英文常量；
  - `MetricInfo.type` 收窄为内部词表 `Literal["atomic","derived"]`，`__post_init__` 走
    `parse_metric_type`（构造即 parse 层，中英文都收）。
- 对外契约：query.json 中文值照旧可用；`metric_schema.json` 不改（metric.py 侧后续接入同一映射，
  受本次可改范围限制未动，见 progress.md）。

## 落位与门禁

- 新增根级模块不产生 core↔metadata 新边；改后跑 `uv run --no-sync lint-imports` 验证。
- golden 测试 `tests/test_sql_builder_golden.py` 逐字节锁定 `build_metric_sql` 六类输出
  （原子/多原子/派生/多指标 UNION/cte_refs/排序限制）+ 错误文案，重构前后运行一致。
