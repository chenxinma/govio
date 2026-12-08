# A5 FRD：摄取波次 DAG 与分类增量（deleted 诚实 diff）

> 归属：`docs/task-plan.json` round8 A5（收官）。依据
> [round8 实施简报](../../plans/2026-12-07-round8-implementation-brief.md) §A5 + 决策 D5（最终版）。
> 分类键真源：[graphmodel.py](../../../src/govio/graphmodel.py)（A3 落库的元模型 `diff_key` /
> `dynamic_attrs`，本任务只消费不声明）。前置：A4 仓储化（ChangeSet 四分类桶已就位，
> `deleted` 恒空由本任务填充）。

## 1. 背景与目标

A4 之后元数据状态在 `MetadataRepository`（SQLite），增量分类只有
added/updated/skipped——源库删表/删列后仓储与图里永远留着幽灵行，"这个字段去哪了"
无法回答；摄取顺序（meta → std → compliance → rel → metric）只是文档纪律，
`COMPLIES_WITH` 先于 `Col` 摄取只有 loader 层零散守卫。本任务（简报 §A5）：

1. **Wave 1–4 依赖强制**：引用完整性升为**仓储层内核校验**（CLI 推荐顺序不变）：
   - Wave 1（原子批次）：Datasource / PhysicalTable / Col / OWNS / HAS_COLUMN
   - Wave 2（独立）：Standard
   - Wave 3（依赖 Col）：COMPLIES_WITH
   - Wave 4（依赖 PT/Col）：RELATES_TO、Metric / Dimension 及其 5 类指标边
   - Wave 违规输入 → **可读错误**（报缺哪个前置 Wave 的什么实体）；同批 Wave 1
     部分失败**不落半态**（原子性）
2. **分类 diff 键语义补强**（A.3 表）：Wave 1 按 datasource_name/full_table_name/column
   快照 diff；Standard 按 standard_id 属性 diff（**容忍 pivot 动态列漂移**，消费
   graphmodel `dynamic_attrs`）；COMPLIES_WITH 按 (column, standard_id)；RELATES_TO 按
   (source, target, relationship_type)；Metric 按 code + version/effective_from
3. **删除语义二分**：源侧事实（表/列/标准及 Wave 1 结构边）随快照 diff 产生
   `deleted` 分类；治理决策（贯标/关系/指标）**永不自动删**

**deleted 处置（D5 拍板方案 A）**：`deleted` **仅进口径报告**（import-report `changes`
增 deleted 计数——本任务唯一被授权的输出形状扩展）；图中幽灵节点留待 `--mode rebuild`
清理；`--mode update` 不做物理删、不做墓碑（图侧墓碑建模在 backlog B6）。

## 2. CLI 契约

`meta` 各子命令旗标、stdout/stderr 双路、退出码不变；既有错误文案不变。
`import-report.json` **唯一扩展**：`changes`（`nodes`/`edges`/`totals`）每项增
`deleted` 计数（三键 → 四键），其余字段逐字节兼容。CSV 产物 golden 不变。

## 3. 验收

1. Wave 违规输入报可读错误（用例：先 metric 后 meta、COMPLIES_WITH 先于 Col 等）
2. 同批次 Wave 1 部分失败不落半态（原子性用例）
3. deleted 计数有测试用例（源侧事实消失 → `changes.deleted` 计数；治理决策消失 →
   不计 deleted 不自动删）
4. 现有 694 passed / 18 skipped 不减少；`test_meta_idempotent` 幂等回归、graphmodel
   golden、A1 契约测试全绿
5. 四门禁绿：`ruff check .` / `ruff format --check .` / `pytest tests/` / `lint-imports`

## 4. 明确不做

级联影响报告、图侧墓碑建模、`meta review`/candidates 机制（backlog B6）；
`--mode update` 物理删除（D5：幽灵留 rebuild 清理）。

## 5. 边界

- 可改：`src/govio/metadata/repository.py`、`src/govio/metadata/import_report.py`、
  `src/govio/cli/meta/`、`tests/`、`docs/tasks/A5-ingest-waves-lifecycle/`
- 禁改：`docs/task-plan.json`、`docs/roadmap.md`、`docs/specs/README.md`；
  `docs/specs/` 其余与 `src/govio/graphmodel.py` 如需同步改动写进 progress.md
  「待整合者同步」；不动 graph/ loaders、core/、observe_data/、
  `src/govio/metadata/export.py`（make_csv 老路径，不走仓储，见 progress.md 已知缺口）
