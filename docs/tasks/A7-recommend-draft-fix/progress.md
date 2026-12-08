# A7 meta recommend 不直写定稿边 — progress.md

## 目标

`data_standard_recommend` 停止直写定稿边 `COMPLIES_WITH.csv`，改为每 schema 落**推荐初稿**
`recommendations_<schema>.csv`（恢复注释掉的 `_recommendations_confirm` 意图）；stdout 提示语同步
（初稿位置 + 定稿方式）；`--apply-directly` 逃生阀不引入不保留；定稿通道零新命令（人审初稿 →
手工整理 `COMPLIES_WITH.csv` → 既有 `meta graph` 导入）。breaking，随 0.9.0 发版（决策 D1/D6）。
需求/设计：`docs/tasks/A7-recommend-draft-fix/FRD.md` + `design.md`。

## 改动清单

| 文件 | 改动 |
|---|---|
| `src/govio/metadata/recommend_entry.py` | 删直写块（merge `Col.csv`/`Standard.csv` + 写 `COMPLIES_WITH.csv`）与 `csv_dir` 参数；新增 `_recommendation_draft()`（推荐行置首加 `:START_ID(Col)` / `:END_ID(Standard)`，由 `node_id.make_id` 与 `meta meta` 赋 ID 同口径生成）；每 schema 落 `recommendations_<schema>.csv`（UTF-8、恒落盘）；业务键缺失行剔除并打印条数 |
| `src/govio/cli/std_recommend.py` | 结尾提示语替换：「✓ 关系文件已生成: …」→ 初稿位置（逐 schema 路径）+ 定稿指引（人审 → `COMPLIES_WITH.csv` → `meta graph`）；不再下传 `csv_dir`（CLI 层签名与 `--csv-dir` 校验/回显不变） |
| `tests/test_recommend_draft.py` | 新建 6 用例（见下） |
| `docs/specs/metadata.md` | recommend_entry 节：新签名、初稿格式（13 列表）、行口径、定稿链路 |
| `docs/specs/cli.md` | 子命令表 `meta recommend` 行、`recommend` Subcommand 节（breaking 说明随 0.9.0）、`std_recommend.py` 节（提示语契约） |
| `skills/govio-meta/SKILL.md` | 新增「数据标准推荐 → 人工定稿（COMPLIES_WITH）」流程节；硬性约束 2 补唯一例外（人工定稿产物）；子命令表 / 命令速查 / 结果说明同步 |
| `docs/tasks/A7-recommend-draft-fix/` | FRD.md + design.md + progress.md + status.json |

## 实现决策（FRD 委托项裁定）

1. **初稿格式 = 定稿同构两列 + 推荐器输出 11 列原形状**（13 列，见 design.md §2）。
   前两列 `:START_ID(Col)` / `:END_ID(Standard)` 与 `COMPLIES_WITH.csv` 表头逐字同构，由 `node_id.make_id`
   按同一业务键（`column` / `recommended_standard_id`）确定性生成，与 `Col.csv`/`Standard.csv` 的 `:ID(...)`
   必然一致 → 人工定稿零换算（删行 + 只留两列 + 另存）。对比纯推荐器形状方案（定稿需两次手工联表换算 ID）
   与旧 merge 方案（`column` 单键 inner join：联不上静默丢行、同名扇出），本方案兼得「易转定稿」与「行数可预期」。
2. **业务键缺失行**（`column` 或 `recommended_standard_id` 为 NaN/空白）无法生成节点 ID，
   剔除并打印 `⚠ 跳过 N 条业务键缺失的推荐行…`（对齐 `assign_node_ids` 缺键纪律；推荐场景不中断、不静默）。
3. **`--apply-directly` 处理**：全仓检索（src/tests/skills/docs-specs）确认该旗标**在代码中从未存在**
   ——它只是架构讨论稿 §5 问题 7 的备选项，A7/D 拍板「直接切初稿模式」。故无旗标/分支可删，
   本次保证其不被引入；FRD §3-4 与 cli.md 已注明，防止迁移时误找过渡旗标。
4. **`data_standard_recommend` 去 `csv_dir` 参数**（唯一用途随直写退役）；`std_recommend()` CLI 层签名
   不变（`commands.py` 边界外，`--csv-dir` 解析 `filter.schemas` 的既有语义不受影响）。

## 测试

`tests/test_recommend_draft.py`（6 个，桩掉 StandardLoader/TDSLoader/create_recommender，不依赖 TDS 库）：

1. `test_writes_draft_per_schema_without_complies_with` — 每 schema 落初稿、不产生 COMPLIES_WITH.csv
2. `test_draft_keeps_positive_score_rows_with_resolvable_keys` — 行口径（score>0 + 业务键非空）与剔除条数提示
3. `test_draft_columns_begin_with_complies_with_pair` — 13 列形状逐列锁定，前两列 = `make_id(...)` 值
4. `test_draft_header_written_when_no_positive_scores` — 空初稿仍落表头
5. `test_std_recommend_hints_draft_location_and_finalize_flow` — 提示语含逐 schema 初稿路径 + COMPLIES_WITH.csv + meta graph
6. `test_std_recommend_does_not_report_stale_complies_with` — 目录有陈旧 COMPLIES_WITH.csv 也不再误报「关系文件已生成」

现状盘点：原「直写行为」没有任何既有用例断言（`tests/` 下仅 `test_lazy_imports.py` 引用
`StandardRecommender` 导出、`test_real_mysql.py` 注释提及 `order_no`，均与直写无关），故全部为新增。

## 验证命令与结果

```bash
uv run ruff check .                     # All checks passed!
uv run ruff format --check .            # 122 files already formatted
uv run pytest tests/                    # 640 passed, 18 skipped（含新增 6 个）
```

## Breaking 清单（release notes 素材，随 0.9.0 与 A2 攒一次发版）

1. `meta recommend` 不再产出 `COMPLIES_WITH.csv`（直写定稿边行为移除）；产物为初稿
   `recommendations_<schema>.csv`，定稿需人工整理后经 `meta graph` 导入。依赖直写产物的脚本/流水线需改造。
2. `data_standard_recommend()` 公开签名移除 `csv_dir` 参数。
3. `meta recommend` stdout 结尾提示语变更（「✓ 关系文件已生成」→ 初稿位置 + 定稿指引）。
4. `--apply-directly` 逃生阀：从未在代码中存在，拍板不引入不保留（无旗标删除动作，记录防误找）。

## 遗留问题

- 初稿 `:START_ID(Col)` 若与导出的 `Col.csv` 不一致（如初稿生成后源侧 column 业务键变更），
  `meta graph` 的 orphan 校验会兜住；定稿人审时按 import-report 修正即可（与既有导入校验口径一致）。
- `batch_recommend` 返回零行且零列（输入表完全无列）时 `recommendations["recommendation_score"]`
  会 KeyError——**改动前即存在的边缘缺陷**，本次不扩权修复（A7 只做行为纠正）。
- 发版事项（tag / GitHub Release / PyPI / release notes 汇总）随 0.9.0 统一做（D1，owner 线）。

## 待整合者同步

- `docs/task-plan.json`（禁改）round8 条目仍写「meta recommend 直写贯标边行为变更，--apply-directly 逃生阀过渡」，
  与 D 拍板（不保留逃生阀、直接切初稿）不一致，请整合者更新为「直写→初稿（无逃生阀）」。
- 版本号升 0.9.0（pyproject/uv.lock/install/packaging 统一）由整合者随 A2 breaking 合并时统一升（D1）。
- release notes 用上面 Breaking 清单四条。
