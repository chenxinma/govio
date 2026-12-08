# A7 功能需求文档：meta recommend 不直写定稿边（初稿→人审→定稿）

> 本文件是 govio 仓库改动任务的**功能需求文档（FRD）**，自包含、可直接作为实现输入。
> 依据：`docs/plans/2026-12-07-round8-implementation-brief.md` §A7 + 文末决策记录 D1/D6（最终版）。
> 性质：**明确声明的 breaking 变更**，随 0.9.0 与 A2 攒一次发版（D1）。

## 1. 背景与现状危险行为

`govio-cli meta recommend`（`cli/std_recommend.py` → `metadata/recommend_entry.data_standard_recommend`）
把 k-NN 推荐结果**直接写成定稿边文件 `COMPLIES_WITH.csv`**（Col → Standard 贯标边）：

- 推荐是机器推测（相似度得分），贯标是治理决策；机器推测未经人审就以定稿边格式落盘，
  下游 `meta graph` 直接导入即成图中定稿边——**人审缺位**。
- 代码中还留着被注释掉的初稿意图（`_recommendations_confirm.to_csv(output / f'_recommendations_{schema}.csv', ...)`），
  说明「推荐出初稿、人审定稿」才是本意，直写是历史走样。
- 附带问题：直写前用 `column` 单键 inner join `Col.csv`/`Standard.csv` 取节点 ID，联不上**静默丢行**、
  同名列出现在多表时**扇出**，产物行数不可预期。

## 2. 新契约

### 2.1 产物：初稿文件（不再产出 COMPLIES_WITH.csv）

`data_standard_recommend` 对每个 schema 落一份**推荐初稿** `recommendations_<schema>.csv`
（UTF-8，index=False，无论是否有推荐行都落盘、至少有表头）。**任何情况下不再写 `COMPLIES_WITH.csv`。**

初稿 CSV 格式（13 列，列序固定）：

| # | 列 | 说明 |
|---|---|---|
| 1 | `:START_ID(Col)` | 列节点 ID，`node_id.make_id("Col", column)` 确定性生成 |
| 2 | `:END_ID(Standard)` | 标准节点 ID，`node_id.make_id("Standard", recommended_standard_id)` |
| 3 | `column` | 列全限定业务键（`<datasource>.<schema>.<table>.<column>`） |
| 4 | `column_name` | 列名 |
| 5 | `full_table_name` | 表全限定标识 |
| 6 | `name` | 列注释 |
| 7 | `table_name` | 表名（full_table_name 末段） |
| 8 | `dtype` | 数据类型 |
| 9 | `data_type` | 类型串 |
| 10 | `recommended_standard_id` | 首选推荐标准 ID |
| 11 | `recommended_standard_name` | 首选推荐标准名 |
| 12 | `recommendation_score` | 推荐得分（相似度归一分） |
| 13 | `top_recommendations` | Top-N 候选 JSON（`[{standard_id, standard_name, score, rank}]`） |

行口径：`recommendation_score > 0`（沿用原 `_recommendations_confirm` 过滤）；
业务键（`column` / `recommended_standard_id`）为空的行无法生成节点 ID，**剔除并在 stdout 打印条数**
（对齐 `node_id.assign_node_ids` 缺键即不入产物的纪律，但推荐场景不中断、只降噪）。

### 2.2 前两列为什么与 COMPLIES_WITH 同构（格式论证）

- **定稿零换算**：`COMPLIES_WITH.csv` 的契约就是 `:START_ID(Col),:END_ID(Standard)` 两列。
  前两列同构后，人工定稿 = 删掉不确认的行 → 只留前两列 → 另存 `COMPLIES_WITH.csv`，无联表、无手工算 ID。
- **ID 与导入链路天然一致**：两列由既有 `node_id.make_id` 按 `meta meta` 赋 ID 的同一算法、
  同一业务键（`column` / `standard_id`）生成，与 `Col.csv`/`Standard.csv` 里的 `:ID(...)` 必然相等，
  不需要（也不再）联接这两个 CSV。旧 merge 方案的静默丢行 / 同名扇出问题随之消失。
- **审阅信息完备**：其余 11 列即推荐器输出原形状（业务键、注释、类型、推荐标准名、得分、Top-N 候选），
  人审无需反查任何文件即可判断「这一列该不该贯这个标准」，候选列还支持「首选不对但次选对」的人工改判。

对比另一候选（纯推荐器形状、无 ID 列）：定稿时需人工把 `column`/`recommended_standard_id`
两次联接 `Col.csv`/`Standard.csv` 换算成 10 位节点 ID，手工换算易错且无从校验，不符合「易手工转定稿」。

### 2.3 stdout 提示语（替换原「✓ 关系文件已生成」）

`cli/std_recommend.py` 在 `data_standard_recommend` 成功后打印：

```
✓ 推荐完成！
✓ 推荐初稿已生成（每 schema 一份，仅供人工审阅，不是定稿边）:
  - <output_dir>/recommendations_<schema>.csv（逐 schema 列出实际路径）
→ 初稿需人工定稿：审阅后仅保留确认行的 :START_ID(Col) 与 :END_ID(Standard) 两列，
  另存为 COMPLIES_WITH.csv 放入 meta graph 的 --output 目录，再运行 govio-cli meta graph 导入。
```

（逐字文案以 `design.md` §4 为准。）

### 2.4 定稿通道：零新命令（D6）

人审初稿 → 手工整理 `COMPLIES_WITH.csv` 落 `--output` → 既有 `meta graph` 导入
（import-report 的 duplicate/missing/orphan 校验把关）。**不新增** `meta review` / candidates /
审计机制（backlog B6）。

## 3. Breaking 清单（随 0.9.0 发版，release notes 素材）

1. `meta recommend` **不再产出 `COMPLIES_WITH.csv`**：依赖直写产物的脚本/流水线会拿不到定稿边文件，
   必须改为「人审初稿 → 手工整理 COMPLIES_WITH.csv → `meta graph`」。
2. `data_standard_recommend()` 公开签名**移除 `csv_dir` 参数**（原唯一用途是直写前联接
   `Col.csv`/`Standard.csv`，随直写一并退役）。`std_recommend()` 的 CLI 层签名不变
   （仍接收并校验/回显 `--csv-dir`，供 `cmd_recommend` 解析 `filter.schemas` 的既有语义不受影响）。
3. `meta recommend` **stdout 结尾提示语变更**：「✓ 关系文件已生成: …/COMPLIES_WITH.csv」
   替换为初稿位置 + 定稿指引（见 §2.3）。
4. **`--apply-directly` 逃生阀不引入、不保留**：经全仓检索，该旗标**在代码中从未存在**
   （仅是架构讨论稿 §5 问题 7 的备选项），A7/D 拍板「直接切初稿模式」——
   故无旗标删除动作；在此记录防止迁移时误找过渡旗标。

## 4. 明确不做（范围纪律）

- 不加 `meta review` / `meta candidates` / 核验清单 / 审计机制（backlog B6）。
- 不改推荐算法（`recommender.py` 权重、k-NN、得分口径不动）。
- 不改 `COMPLIES_WITH.csv` 边文件格式与 `meta graph` 导入链路（含 import-report 校验）。
- 不改 `meta compliance`（TDS 已有贯标关系导出，与推荐无关）。
- 不动 `cli/meta/commands.py`、`cli/meta/parser.py`（ownershipRule 边界外；`--csv-dir` 等旗标定义不变）。

## 5. 测试要求

现状盘点：`tests/` 下**没有**断言直写行为的既有用例（仅 `test_lazy_imports.py` 引用
`StandardRecommender` 导出、`test_real_mysql.py` 注释提及 `order_no`），故以新增用例为主，
落 `tests/test_recommend_draft.py`：

1. `data_standard_recommend` 每 schema 落 `recommendations_<schema>.csv`，且**不产生**
   `COMPLIES_WITH.csv`；
2. 初稿形状：前两列为 `:START_ID(Col)` / `:END_ID(Standard)`，值等于 `make_id(...)`；
   含审阅列（`recommendation_score`、`top_recommendations`、`recommended_standard_name`、`column`）；
3. 行口径：`recommendation_score > 0` 且业务键非空；被剔除的行打印条数；
4. 无任何正分推荐时仍落表头文件（空初稿可预期）；
5. `std_recommend` stdout 含初稿位置（逐 schema 路径）与定稿指引（`COMPLIES_WITH.csv` + `meta graph`），
   且不再打印「关系文件已生成」（即使目录里有陈旧 COMPLIES_WITH.csv 也不误报）。

门禁：`uv run ruff check .` / `uv run ruff format --check .` / `uv run pytest tests/` 全绿。

## 6. 验收清单

- [ ] `meta recommend` 产物为初稿 `recommendations_<schema>.csv` + 提示语，不再产生 `COMPLIES_WITH.csv`
- [ ] 初稿 CSV 格式按 §2.1 定明，前两列与 COMPLIES_WITH 同构、人审后易手工转定稿
- [ ] `--apply-directly` 不在代码/CLI 中存在（不引入、不保留）
- [ ] 定稿通道零新命令
- [ ] tests 覆盖 §5 全部 5 项
- [ ] docs/specs/metadata.md、docs/specs/cli.md、skills/govio-meta 同步（推荐→人审→COMPLIES_WITH.csv→meta graph 链路）
- [ ] 三门禁全绿；breaking 清单记入 progress.md 与本 FRD
