# A4 FRD：MetadataRepository + ChangeSet（仓储化）

> 归属：`docs/task-plan.json` round8 A4。依据
> [round8 实施简报](../../plans/2026-12-07-round8-implementation-brief.md) §A4 + 决策 D3（最终版）。
> 分类键真源：[graphmodel.py](../../../src/govio/graphmodel.py)（A3 落库的元模型 `diff_key`，本任务只消费不声明）。

## 1. 背景与目标

现状：`--output` CSV 目录就是元数据共享状态——`cli/meta/merge.py` 在目录上做增量合并、
把分类计数写 `import-delta.json`，`meta graph` 再从目录 + delta 文件拼 `import-report.json`。
CSV 既是状态又是交付物，目录即数据库。

目标（简报 §A4）：以嵌入式数据库为载体的**元数据仓储**，CSV 降为导出格式：

- **落位与载体（D3 已拍板）**：`~/.govio/meta.sqlite3`（与 `config.yaml` 同级，全局单份），
  stdlib `sqlite3` + WAL，**零新依赖、uv.lock 不动**。路径可注入：显式传 `Path` 或
  环境变量 `GOVIO_HOME`（仓储文件 `$GOVIO_HOME/meta.sqlite3`），测试用 `tmp_path`，
  不污染真实 `~/.govio/`。
- **隔离**：业务键天然带数据源前缀全限定标识（`<datasource>.<schema>.<table>` 等），
  多项目共用仓储按 datasource 命名空间天然隔离；仓储丢失可由 `--output` CSV
  或源重放重建（非唯一真源，`adopt_csv_dir` 即重建通道）。
- **接口**：`apply(ChangeSet)` / `snapshot()` / `diff()` / `export_csv(dir)`。
- **ChangeSet 一等公民**：`added/updated/skipped/deleted` 四分类。分类算法收编
  `merge.py` 消费的 `classify_rows`（键不存在→新增；键存在值同→跳过；键存在值异→更新；
  NaN 归一空串）；**分类键消费 graphmodel A.3 `diff_key` 声明，不重复声明**。
  `deleted` 本步恒空（A5 才做删除语义二分，不新增删除行为）。
- **`import-delta.json` 机制退役**：增量计数改由仓储 pending 表承载（`take_changes()` 取走清零）。

## 2. CLI 契约（零变化）

`meta` 全部子命令（meta / std / compliance / rel / metric / graph / recommend / schema /
import-schema）的旗标、stdout/stderr 双路、退出码、JSON 形状**逐字节不变**。
`import-report.json` 的 `changes` 口径（`nodes`/`edges`/`totals` × `added/updated/skipped`
三键，**不含 deleted**）、`import_counts`、三项校验字段（`duplicate_node_ids` /
`missing_required` / `orphan_edges`，含样例文案与行号口径）逐字节兼容。
CSV 产物（`--output` 目录）与旧 merge 产物逐字节一致（golden，`tests/golden/graphmodel/`，
os.linesep 归一口径）。

## 3. 范围（strangler fig 四步，一步一提交）

1. **影子落地**：新建 `src/govio/metadata/repository.py`；meta 各 step 写 CSV（merge.py 照旧）
   同时写仓储（`diff` + `apply`）。
2. **import-report 改读仓储**：`_write_import_report` 先 `adopt_csv_dir`（目录现状收编，
   覆盖手工/旧产物目录与仓储丢失重建），再从 `snapshot()` 出 `import_counts` 与三项校验、
   从 `take_changes()` 出 `changes`；`import-delta.json` 停止写入/读取并退役。
3. **loader 改消费 ChangeSet**：各 step 改为「`adopt_csv_dir` → `diff` → `apply` →
   `export_csv(output)`」，跨 step 读取（PT/Col/Standard 的 node_id 索引）改读仓储；
   图 loaders 仍读导出 CSV 文件（falkordb-bulk-loader 需要文件）。
4. **`merge.py` 删除**：相关直测改走仓储路径，golden 不变。

## 4. 明确不做

- 删除语义（`deleted` 分类的产生与图侧墓碑）——A5 / backlog B6；
- CLI 新旗标（如 `--repo`）——注入只走参数/`GOVIO_HOME`；
- `graph/` loaders 改造（只消费导出 CSV，不动）；`metadata/export.py` make_csv 老路径不动；
- 依赖变更（stdlib sqlite3）。

## 5. 验收

1. 501+ 现有测试全绿（现 682 passed / 18 skipped 不得减少，可新增）；
2. 兼容性硬约束逐项验证（报告口径 / CLI 契约 / golden 字节 / 幂等）并在 progress.md 记录命令；
3. 四门禁绿：`uv run --no-sync ruff check .` / `ruff format --check .` / `pytest tests/` /
   `uv run --no-sync lint-imports`（5 kept）；
4. `merge.py` 删除后重复导入第二轮 `changes` 全 skipped 的幂等用例覆盖
   （`tests/test_meta_idempotent.py` + 仓储级用例）。
