# FRD — A6 B′ 三处重复收敛

## 背景

round8 架构讨论（`docs/plans/2026-12-07-architecture-optimization-discussion.md` 问题③）指出三个 SQL
子系统互不共享模型：caliber 的 `_canonical_expr` 与 sql_builder 生成端毫无共享、query.json 的
`原子/派生` 与 `metric_schema.json` 的 `atomic/derived` 两套词汇、report_ym 强制过滤规则在
sql_builder 硬编码而 caliber 的时间期望另行推断。B′ 收敛为三处最小去重（B.0），机制设计
（MetricIR/QueryPlan/MetricResolver/AST 化）明确不做（backlog B6）。

## 需求（来自 round8 brief §A6，逐条）

1. **表达式归一单点**：`caliber._canonical_expr` 与 `sql_builder._resolve_formula` 的表达式归一/改写
   逻辑收敛到根级共享模块（受 A1 import-linter 契约约束：core→metadata、metadata→core 均禁边），
   两处调用。
2. **约束单点**：`sql_builder._check_report_ym_required` 的 report_ym 强制过滤规则提为共享常量/声明
   （根级落位），caliber 的 time_scope 期望读同一常量（两处推断变一处）。
3. **type 词汇归一**：`MetricInfo.type`（"原子"/"派生"）与 `metric_schema.json`（"atomic"/"derived"）
   在 parse 层互相接受、内部统一；对外契约不变（query.json 仍接受中文值）；schema 文件是对外契约面，
   不改动，映射放 parse 层。

## 验收（brief 原文）

- golden SQL 逐字节锁定：`build_metric_sql` 重构前后输出一致。
- 现有 `tests/test_caliber_*` 用例全绿零改动（确需改须在 progress.md 说明理由）。
- 净代码行数为负（progress.md 给前后行数对比）。
- 三门禁 + `lint-imports` 全绿。

## 边界

- 明确不做：MetricIR/QueryPlan/MetricResolver/AST 化（backlog B6）。
- 禁改：docs/task-plan.json、docs/roadmap.md、docs/specs/、uv.lock.pypi、其他任务测试。
- 纯内部重构：docs/specs/ 过时描述写入 progress.md「待整合者同步」。

## 实测偏差（调研结论，影响设计取舍）

1. `_resolve_formula`（引用补 `t.` 限定）与 `_canonical_expr`（剥限定/压空白/小写/剥 CAST）**无逐字重复
   代码**，重复的是「表达式文本归一/改写逻辑分散在两个子系统」这一层；合并为一个函数会改变行为
   （golden 无法逐字节锁定），故收敛形态为**一个根级单点模块、两处调用**（见 design.md）。
2. caliber 现无 report_ym 语义（全文无该字面量），其 time_scope 期望只认 INTERVAL 式时间窗；而
   `sql build` 契约下时间范围由 `report_ym` 过滤表达——这正是「两处各自推断」的实证。接线方式见
   design.md §2，并在 progress.md 标注输出影响供 review 裁定。
3. `MetricInfo`/`QueryRequest` 在仓库内无调用方（死代码），brief 将 MetricInfo.type 作为工作目标，
   故保留并按需求 3 修正其词汇，不删除。
