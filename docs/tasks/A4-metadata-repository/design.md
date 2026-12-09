# A4 design：MetadataRepository + ChangeSet

> 配套 [FRD.md](FRD.md)。要点：仓储 = 状态，CSV = 导出格式；分类键消费 graphmodel；
> export 逐字节复刻 merge.py 产物（golden 为验收基准）。

## 1. SQLite 表结构（`~/.govio/meta.sqlite3`，WAL）

```sql
CREATE TABLE entities (          -- 当前行状态（每实体按行序）
  kind    TEXT NOT NULL,         -- 'nodes' | 'edges'
  entity  TEXT NOT NULL,         -- 节点类型 / 边类型（如 PhysicalTable / HAS_COLUMN）
  row_key TEXT NOT NULL,         -- 身份键：节点=业务键；边=端点+边属性键 JSON 元组
  pos     INTEGER NOT NULL,      -- 行序；更新=删旧插新（行移动到末尾，与 concat+drop_duplicates(keep="last") 同序）
  payload TEXT NOT NULL,         -- JSON {列名: 字符串值}（NaN/None 归一 ""）
  node_id TEXT,                  -- 节点 string ID（边为 NULL）
  PRIMARY KEY (kind, entity, row_key)
);
CREATE TABLE schemas (           -- 实体列序（导出表头的唯一来源）
  kind    TEXT, entity TEXT,
  columns TEXT NOT NULL,         -- JSON 列名列表（导出列序）
  PRIMARY KEY (kind, entity)
);
CREATE TABLE pending_changes (   -- 增量累计（import-delta.json 的继任者）
  kind TEXT, entity TEXT, category TEXT, count INTEGER,
  PRIMARY KEY (kind, entity, category)
);
```

- 身份键：节点 = `NodeSpec.business_key`（node_id = f(业务键)，行=节点）；边 =
  `EdgeSpec.diff_key` 映射列（`:START_ID(..)`/`:END_ID(..)`/边属性键）。
- 分类键：`NodeSpec.diff_key` / `EdgeSpec.diff_key`（A.3 表）。节点身份键（业务键）与
  分类键（diff_key）仅 Metric 不同（`code` vs `code+version+effective_from`）——
  行身份/去重仍按业务键（node_id 语义），分类按 A.3 声明（键列缺失时
  `classify_rows` 原有「在场键列」回退不变）。

## 2. ChangeSet 形状

```python
@dataclass(frozen=True)
class EntityChanges:
    entity: str                    # 实体名
    rows: pd.DataFrame             # 本次输入行（原序，apply 保序重放）
    categories: tuple[str, ...]    # 逐行分类，len == len(rows)
    # 四分类视图（A4 deleted 恒空，A5 才产生）：
    # .added / .updated / .skipped / .deleted -> DataFrame
    # .counts() -> {"added": n, "updated": n, "skipped": n, "deleted": n}

@dataclass(frozen=True)
class ChangeSet:
    nodes: dict[str, EntityChanges]
    edges: dict[str, EntityChanges]
    # .report_changes() -> import-report.json 的 changes 结构（3 键，不含 deleted）
```

- 分类算法收编 `classify_rows`（import_report → repository 迁移，算法不动）；
  行级分类一次扫描出逐行类别，计数由行级结果派生（单一实现）。
- `report_changes()` 保持 `{"nodes": {name: {added,updated,skipped}}, "edges": …,
  "totals": …}` 三键口径（逐字节兼容；`deleted` 只在 ChangeSet 内部存在，A5 才进报告）。

## 3. 接口（MetadataRepository）

| 方法 | 语义 |
|---|---|
| `diff(frames)` | `frames` = {实体名: DataFrame}，对当前状态分类 → `ChangeSet`（不落库） |
| `apply(changeset, record_changes=True)` | 按输入行序 upsert（更新行移到末尾=merge 同序）、更新列序、累计 pending |
| `snapshot()` | {文件名: ParsedNodeCsv/ParsedEdgeCsv}，与 `parse_*_csv(export 产物)` 同构（字符串值、行序=导出行序） |
| `export_csv(dir)` | 按 schemas 列序 `to_csv(index=False)` 落盘（节点 `:ID(T)` 置首）；只写已登记实体 |
| `take_changes()` | pending 取走清零 → report `changes` 结构 |
| `adopt_csv_dir(dir)` | 目录现状收编进仓储（`record_changes=False`）：手工/旧产物目录与「仓储丢失由 CSV 重建」的同一通道；解析口径同 `parse_*_csv`（表头不合约定跳过），节点 CSV 兼容 `:ID`+`node_id` 双列历史产物与缺 ID 重生成（收编 `_load_csv_with_node_ids` 的治愈逻辑） |

行序/列序的逐字节等价依据（对 merge.py 的 pandas 行为逆向锁定）：

- 行序：`concat([existing, new])` + `drop_duplicates(keep="last")` ≡「未触碰旧行保持原序在前，
  全部输入行（含 skipped）按输入序在后」≡ dict upsert（命中即删旧插新）逐行重放。
- 节点列序：`concat` 列并集 = 先见列序 + 新列追加 ≡ schemas 首见并集。
- 边列序：`known = dedup ∪ 本次输入列`，未知既有列丢弃、全空元数据列剔除 ≡
  schemas = `dedup + 本次输入元数据列`，导出时再按「当前行非空」过滤。
- 值：仓储存字符串（NaN/None → ""），导出 `to_csv` 写字符串；与 merge 写 typed df 的
  `to_csv` 在单轮（golden）逐字节一致，多轮场景更稳定（无 read_csv 反序列化 dtype 漂移）。

## 4. 四步迁移矩阵（strangler fig，一步一提交）

| 步 | 写 CSV | 写仓储 | import-report 数据源 | 跨 step 读 | merge.py |
|---|---|---|---|---|---|
| 1 影子落地 | merge.py（不变） | `diff`+`apply` 影子 | 目录 + import-delta（不变） | `_load_csv_with_node_ids` | 在用 |
| 2 报告改读仓储 | merge.py（不再记 delta） | 同上 | `adopt` + `snapshot()` + `take_changes()`；import-delta.json 退役 | 不变 | 在用（纯 CSV 合并） |
| 3 loader 消费 ChangeSet | `export_csv(output)` | `adopt`→`diff`→`apply` | 不变 | 仓储 `node_frame()` | 弃用 |
| 4 删除 | 同上 | 同上 | 不变 | 同上 | **删除** |

`meta graph` 语义不变量：图 loaders 始终读 `--output` 下的 CSV 文件（falkordb-bulk-loader
需要文件）；CSV 来源从「目录 merge 状态」变为「仓储 `export_csv` 产物」。

## 5. 兼容性风险点（与处置）

- **Metric 分类键**：A.3 diff_key = `code+version/effective_from`，与 merge 的 `key_col=code`
  在「同 code 换 version」场景分类不同（updated vs added）。按任务书「分类键消费 A.3 声明，
  勿重复声明」取 A.3；现有测试对该场景无断言（changes 形状与幂等口径不受影响）。
- **手工编辑既有实体的 CSV**：`adopt_csv_dir` 是 upsert 收编（不删除、整行覆盖），与
  「直接改文件」的旧世界在删行/缺列编辑场景有差异；删除语义属 A5，此处文档化。
- **import-delta.json 退役**：`tests/test_import_report.py` 的 delta 累计用例随之改写为
  仓储 `take_changes()` 同构用例（改动理由记 progress.md）。
