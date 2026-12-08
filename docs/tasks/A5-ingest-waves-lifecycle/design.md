# A5 design：摄取波次 DAG 与分类增量（deleted 诚实 diff）

> 配套 [FRD.md](FRD.md)。要点：Wave/引用校验进 `MetadataRepository.apply`（内核强制、
> 整批校验先行 + 失败回滚 = 原子性）；deleted 由**范围内快照 diff** 产生（源侧事实
> 二分），仅进 import-report `changes`；分类键/动态列容忍消费 graphmodel 声明。

## 1. Wave DAG 与校验点（仓储层，`repository.py` 单点声明）

```
Wave 1（原子批次）    : Datasource + PhysicalTable + Col + OWNS + HAS_COLUMN
Wave 2（独立）        : Standard
Wave 3（依赖 Col）    : COMPLIES_WITH
Wave 4（依赖 PT/Col） : RELATES_TO、Metric/Dimension + 5 类指标边
```

声明常量：`WAVE_ENTITIES`（实体 → 波次）、`WAVE_PREREQS`（波次 → 前置实体）、
`SOURCE_FACT_ENTITIES`（删除语义二分的源侧集合）。wave 归属属 A5 领域知识，
graphmodel 未声明且本任务禁改 → 落 `repository.py`（见 progress.md 待整合者同步）。

**校验点 = `apply()` 落库前整批校验**（`diff()` 保持纯分类不落库）：

1. **波次门**：批次内每个实体的前置实体须在「仓储状态 ∪ 同批输入」中非空；
   违规抛 `WaveViolationError`，文案报缺哪个前置 Wave 的什么实体：
   `摄取波次违规: Metric（Wave 4）依赖 Wave 1 的 PhysicalTable、Col，尚未摄取；请先运行 meta meta`。
2. **引用完整性**：每条边行的两个端点 ID 非空且存在于「状态 ∪ 同批」节点 ID 集；
   违规抛 `DanglingReferenceError`（报实体/行号/端点/节点类型）。
   两者共基类 `IngestViolationError(ValueError)`，steps 统一捕获转 `❌ {e}` 可读错误。

**原子性机制**：校验整批先行，全部通过才开始写；写路径包 `try/except BaseException:
rollback`，任何中途失败（含 SQLite 异常）不落半态。Wave 1 的 step 侧构建为**单个
ChangeSet 一次 apply**（5 实体同批，部分失败整批不落）；Metric/Dimension 及其 5 边
同批一次 apply（Wave 4 单元）。

## 2. 分类 diff 键（消费 graphmodel `diff_key` / `dynamic_attrs`，不重复声明）

| 类别 | diff 键（A.3） | 增量判定 | deleted（快照 diff） |
|---|---|---|---|
| Datasource/PT/Col/OWNS/HAS_COLUMN | datasource_name / full_table_name / column（边为端点+属性键） | 属性逐列比对 | **范围内**已有键不在输入 → deleted |
| Standard | standard_id | 属性 diff，**容忍 pivot 动态列漂移**（比对列取输入∩已有交集，列集漂移不算更新；消费 `NodeSpec.dynamic_attrs`） | 全量快照：已有 standard_id 不在输入 → deleted |
| COMPLIES_WITH | (column, standard_id) | 边存在性 + 属性 | 永不自动删 |
| RELATES_TO | (source, target, relationship_type) | 端点 + 属性 | 永不自动删 |
| Metric | code + version/effective_from | 定义版本 | 永不自动删 |

**Wave 1 范围（快照 diff 的多数据源安全）**：全限定标识 `<datasource>.<schema>.…` 的
数据源段即命名空间（A.3「datasource 前缀保证跨源不碰撞」）。本次 diff 调用的
**覆盖命名空间** = 输入行推导：Datasource/PT/Col 输入键的首段 + 输入边行端点
（经 `node_id → 业务键` 解析）的首段。已有 Wave 1 行仅当「键不在输入 ∧ 命名空间被
覆盖」才 deleted；其他数据源的行不动（多次 `meta meta` 多个快照 ChangeSet 互不干扰）。
边行的端点解析对「本批即将删除的节点」用 diff 时点（apply 前）状态，结构边随其
源侧端点同批退休，不留孤儿。Standard 无数据源前缀，按全量快照（单 TDS 治理库语义；
多 workspace 共仓储的 Standard 隔离不在本任务范围，见 progress.md）。

**deleted 流转（D5 方案 A）**：`diff` 把范围内消失的旧行计入 `EntityChanges.deleted_rows`
→ `apply` 把这些行键从仓储状态移除（仓储=状态真源，导出 CSV 随之收缩）→
`pending_changes` 累计 deleted 计数 → `take_changes()` 随 `changes` 进
import-report（每实体 + totals 四键）。**图侧不做任何动作**：`--mode update` 只
upsert，幽灵节点留图中待 `--mode rebuild`（清空重导即消失）；不做墓碑（backlog B6）。

## 3. `import-report.json` 形状扩展（唯一授权）

`changes` 每项（含 `totals`）三键 → 四键：`{"added", "updated", "skipped", "deleted"}`。
常量口径：`ROW_CATEGORY_KEYS`（输入行三键，classify_rows/row_categories 不变）、
`CHANGE_KEYS = REPORT_CHANGE_KEYS`（四键报告口径）。据此更新的形状断言见
progress.md「形状断言变更理由」。

## 4. Step 管线适配（`cli/meta/steps.py`）

- `step_meta_export`：HAS_COLUMN/OWNS 改由**输入帧**构建（与 `export.make_csv`
  同口径；单轮字节不变，golden 锁定），5 实体单 ChangeSet 一次 apply；
  跨数据源累计由范围内快照 diff 保持（旧数据源行/边不在覆盖范围 → 不动）。
- `step_metric_export`：Metric/Dimension + 非空边合并单批一次 apply。
- 各 step 的 `repo.diff/apply` 统一捕获 `IngestViolationError` → `❌ {e}`（stderr）+
  既有失败返回约定（None/False）。step 既有前置守卫（友好提示）保留——CLI 契约不变；
  仓储校验是内核兜底（如「已登记但零行」的 PT/Col 时前置守卫放行、内核拒绝）。
