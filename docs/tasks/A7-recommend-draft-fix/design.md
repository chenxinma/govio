# A7 设计：meta recommend 初稿→人审→定稿（不直写定稿边）

> 需求真源：同目录 `FRD.md`。本文定明实现切分、初稿文件格式、提示语文案（逐字）、定稿流程。
> 约束依据：round8 简报 §A7 + 决策 D1/D6（breaking 随 0.9.0；定稿通道零新命令）。

## 1. 实现切分（改动最小化）

| 文件 | 职责 | 改动 |
|---|---|---|
| `metadata/recommend_entry.py` | 数据工作：跑推荐、过滤、落初稿 | 删直写块（merge Col.csv/Standard.csv + 写 COMPLIES_WITH.csv）；删 `csv_dir` 参数；新增初稿落盘 |
| `cli/std_recommend.py` | CLI 层：校验、参数回显、提示语 | 结尾提示语替换（初稿位置 + 定稿指引）；不再下传 `csv_dir`；签名不变 |
| `cli/meta/commands.py` / `parser.py` | 旗标定义与编排 | **不动**（边界外；`--csv-dir` 仍用于解析 `filter.schemas`） |

`data_standard_recommend` 只做数据工作并在其中打印既有 `Schema= ... columns= ...` 行；
面向用户的定稿指引统一放在 `std_recommend`（两处调用方 `meta recommend` 都经过它）。

## 2. 初稿文件格式（FRD §2.1 的实现口径）

每个 schema 一份 `recommendations_<schema>.csv`（UTF-8、`index=False`、恒落盘）：

```python
confirm = recommendations[recommendations["recommendation_score"] > 0]
# 业务键空缺行剔除并打印条数（对齐 assign_node_ids 缺键纪律，不静默、不中断）
draft = _recommendation_draft(confirm)
draft.to_csv(output / f"recommendations_{schema}.csv", index=False, encoding="utf-8")
```

`_recommendation_draft(confirm)` 在推荐器输出 11 列前**置首插入两列**：

```python
draft.insert(0, ":START_ID(Col)", [make_id("Col", k) for k in draft["column"]])
draft.insert(1, ":END_ID(Standard)", [make_id("Standard", k) for k in draft["recommended_standard_id"]])
```

要点：

- `make_id` 是 `meta meta` 赋节点 ID 的同一函数（`node_id.assign_node_ids` 底层同口径），
  业务键分别取 `column`（TDS 抽取的全限定列标识，`database.py` 的 `concat(d.name, ".", t.name, ".", c.name)`
  + datasource 前缀）与 `recommended_standard_id`，与 `Col.csv`/`Standard.csv` 的 `:ID(...)` 必然一致。
- 推荐器输出列原样透传（`column, column_name, full_table_name, name, table_name, dtype, data_type,
  recommended_standard_id, recommended_standard_name, recommendation_score, top_recommendations`），
  即注释掉的 `_recommendations_confirm` 意图的全部内容——初稿 = 确认行全量信息 + 定稿同构 ID 两列。
- 行过滤沿用原 `_recommendations_confirm` 口径（`recommendation_score > 0`）；业务键空缺的行
  （`column` 或 `recommended_standard_id` 为 NaN/空白）无法生成节点 ID，剔除并打印
  `⚠ 跳过 N 条业务键缺失的推荐行（column / recommended_standard_id 为空）`。
- 空初稿（无正分行）仍写表头行——产物存在性可预期，下游脚本不用判文件缺失。

## 3. 定稿流程（人审链路，零新命令）

```
meta meta / meta std（导出 Col.csv / Standard.csv 等）
  → meta recommend（产 recommendations_<schema>.csv 初稿）
  → 人工审阅初稿：删除不确认的行（可按 recommendation_score / top_recommendations 辅助判断；
    首选不对但候选对的，可改 :END_ID(Standard) 对应的 recommended_standard_id 两列一致改判）
  → 仅保留 :START_ID(Col) 与 :END_ID(Standard) 两列，另存为 COMPLIES_WITH.csv，
    放入 meta graph 的 --output 目录
  → meta graph --output ...（既有导入链路 + import-report 三项校验把关）
```

改判换标准的操作口径：`:END_ID(Standard)` 与 `recommended_standard_id` 两列一起改成目标标准
（ID 由 `recommended_standard_id` 经 `make_id("Standard", ...)` 得到；同一 standard_id 的目标 ID
可从 `Standard.csv` 的 `:ID(Standard)` 列查得，无需手工计算）。

## 4. 提示语文案（逐字，`cli/std_recommend.py` 成功分支）

```
✓ 推荐完成！
✓ 推荐初稿已生成（每 schema 一份，仅供人工审阅，不是定稿边）:
  - {output_dir}/recommendations_{schema}.csv    ← 逐 schema 实际路径各打一行
→ 初稿需人工定稿：审阅后仅保留确认行的 :START_ID(Col) 与 :END_ID(Standard) 两列，
  另存为 COMPLIES_WITH.csv 放入 meta graph 的 --output 目录，再运行 govio-cli meta graph 导入。
```

替换原两行：

```
✓ 推荐完成！
✓ 关系文件已生成: {output_dir}/COMPLIES_WITH.csv     ← 删除（含其存在性判断）
```

失败分支（`❌ 推荐失败: {e}` → stderr + exit 1）不变。

## 5. 兼容性与迁移

- **breaking，随 0.9.0 发版（D1）**；breaking 清单见 FRD §3（不产 COMPLIES_WITH.csv /
  `data_standard_recommend` 去 `csv_dir` / stdout 提示语变更 / `--apply-directly` 不引入）。
- 迁移指引（写进 specs 与 skills）：旧「`meta recommend` 直接得到定稿边」的用法改为
  「`meta recommend` 得初稿 → 人审整理 → `COMPLIES_WITH.csv` → `meta graph`」。
- `meta recommend` 的 CLI 旗标（`--kundb/--workspace-uuid/--datasource/--datasources-file/--csv-dir/--output-dir`）
  与退出码契约零变化；`csv_dir` 在命令层的既有用途（解析 `Datasource.csv` 得 `filter.schemas`）不变。
