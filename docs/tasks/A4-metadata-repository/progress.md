# A4 progress：MetadataRepository + ChangeSet（仓储化）

## 目标与结果

以 SQLite（stdlib `sqlite3` + WAL，零依赖、uv.lock 不动）承载元数据仓储
`~/.govio/meta.sqlite3`（`GOVIO_HOME` 可注入），CSV 降为导出格式。strangler fig
四步迁移全部完成，`merge.py` 与 `import-delta.json` 机制退役。

## 提交序列（一步一提交）

| 提交 | 内容 |
|---|---|
| `845d1f7` | docs：FRD + design（SQLite 表结构 / ChangeSet 形状 / 四步迁移矩阵 / 逐字节等价依据） |
| `d019380` | 步骤 1 影子落地：`src/govio/metadata/repository.py`（apply/snapshot/diff/export_csv/take_changes/adopt_csv_dir + ChangeSet 四分类，classify_rows 收编、分类键消费 graphmodel A.3 diff_key）；steps 影子写仓储；`tests/conftest.py`（GOVIO_HOME 隔离）+ `tests/test_repository.py` |
| `1852495` | 步骤 2 import-report 改读仓储：报告以状态帧为数据源（`snapshot()`/`read_csv_dir`）、changes 取 `take_changes()`；`record_merge_delta`/`take_merge_delta`/`DELTA_FILE` 删除（import-delta.json 退役）；`_write_import_report` 先 `adopt_csv_dir` 收编目录现状 |
| `719f1e8` | 步骤 3 loader 改消费 ChangeSet：step 管线 adopt → diff → apply → `export_csv(output)`；跨 step 读取改 `node_frame()`；图 loaders 仍读导出 CSV 文件 |
| `7a71ebc` | 步骤 4 `merge.py` 删除；直测改走仓储路径（杂散列/表头治愈/SUPERSEDES golden，字节不变） |

## 改动文件清单

- 新建：`src/govio/metadata/repository.py`、`tests/conftest.py`、`tests/test_repository.py`、
  `docs/tasks/A4-metadata-repository/{FRD.md,design.md,progress.md,status.json}`
- 修改：`src/govio/cli/meta/steps.py`、`src/govio/cli/meta/graph_ops.py`、
  `src/govio/cli/meta/__init__.py`、`src/govio/metadata/import_report.py`
- 删除：`src/govio/cli/meta/merge.py`
- 测试：`tests/test_import_report.py`（delta 用例退役、帧化）、`tests/test_graphmodel.py`
  （校验入口帧化）、`tests/test_graphmodel_golden.py`、`tests/test_meta_rel_graph_compat.py`
  （merge 直测改仓储路径）

## 验证命令与结果（全绿）

四门禁：

```
uv run --no-sync ruff check .            # All checks passed!
uv run --no-sync ruff format --check .   # 129 files already formatted
uv run --no-sync pytest tests/           # 694 passed, 18 skipped（基线 682+18 不减少）
uv run --no-sync lint-imports            # Contracts: 5 kept, 0 broken
```

兼容性硬约束逐项：

1. **import-report.json 口径**（changes 三键 / import_counts / 三项校验逐字节兼容）：
   - `uv run --no-sync pytest tests/test_import_report.py tests/test_skill_cli_contract.py -q`
     → 39 passed（结构断言 + 检查样例文案逐字节断言：
     `PhysicalTable.csv 第2行: name 为空`、`HAS_COLUMN.csv 第3行: 边端点 ID 为空`）；
   - 端到端 dump（DuckDB→meta/rel/metric→graph 两轮）：`changes` 键集
     `{nodes,edges,totals}`、条目键集 `{added,updated,skipped}`（不含 deleted），
     import_counts/checks 形状与旧口径一致（见下方样例）。
   - 注：简报所称「A1 skills↔CLI 契约测试」对 import-report 形状的锁定实际落在
     `test_import_report.py` 结构断言 + `test_meta_idempotent.py` 集成断言
     （`test_skill_cli_contract.py` 不含 import-report 面）。
2. **CLI 契约零变化**：`meta` 各子命令旗标/退出码/stdout 文案零改动（stdout 汇总计数
   仍为累计口径：`✓ 元数据已导出: 1 个数据源, 2 张表, 3 个字段` 等逐字不变）；
   `test_meta_cli_guard` / `test_meta_cli_sources` / `test_exit_codes` 全绿。
3. **CSV 产物逐字节一致**：`uv run --no-sync pytest tests/test_graphmodel_golden.py -q`
   → 3 passed（steps / make_csv / SUPERSEDES 三个 golden 目录零重捕获，
   os.linesep 归一口径不变；export 用 `DataFrame.to_csv(index=False)` 与 merge 同调用面）。
4. **幂等（第二轮全 skipped，merge.py 删除后仍成立）**：
   `uv run --no-sync pytest tests/test_meta_idempotent.py tests/test_repository.py -q -k
   "idempotent or skipped"` → 7 passed（`test_repeat_import_is_idempotent` 两轮图状态一致、
   第二轮 added=0/updated=0/skipped>0；仓储级 `test_second_round_changes_all_skipped_and_take_clears`）。
   端到端 dump：第一轮 `totals={added:17,updated:0,skipped:0}`，第二轮
   `totals={added:0,updated:0,skipped:17}`。

端到端报告样例（两轮导入）：

```json
{"changes": {"nodes": {...}, "edges": {...}, "totals": {"added": 0, "updated": 0, "skipped": 17}},
 "import_counts": {"nodes": {"PhysicalTable": 2, "Col": 3, "Datasource": 1, "Metric": 1, "Dimension": 1},
                   "edges": {"HAS_COLUMN": 3, "OWNS": 2, "RELATES_TO": 1, "USES_TABLE": 1, "REFERS_COLUMN": 1, "DIMENSION_USED": 1}},
 "checks": [{"name": "duplicate_node_ids", "status": "pass", "count": 0},
            {"name": "missing_required", "status": "pass", "count": 0},
            {"name": "orphan_edges", "status": "pass", "count": 0}]}
```

## 测试调整记录（理由）

- `tests/test_import_report.py`：`import-delta.json` 累计/取走两用例随机制退役删除
  （任务书明确「tests 里如有断言该文件的用例需同步调整」）；等价口径由
  `tests/test_repository.py` 的 `take_changes` 累计/清零/幂等用例覆盖。counts/checks
  入口从 `csv_dir` 改为状态帧（`read_csv_dir` 包装），样例文案新增逐字节断言。
- `tests/test_graphmodel.py`：`run_validation_checks` 入口帧化（一行包装，行为不变）。
- `tests/test_meta_rel_graph_compat.py`：`merge_edge_csv` / `_load_csv_with_node_ids`
  直测改走仓储（`adopt_csv_dir` + `apply` + `export_csv` / `node_frame`），断言不变。
- `tests/test_graphmodel_golden.py`：SUPERSEDES 序列化用例改仓储导出，golden 字节未动。

## 口径说明（有意的行为边界）

- **Metric 分类键**：按任务书「分类键消费 graphmodel A.3 声明」取
  `diff_key=(code, version, effective_from)`（merge 旧口径为业务键 `code`）。行身份/去重
  仍按业务键（node_id 语义）。仅「同 code 换 version」场景的 changes 分类不同
  （added vs updated）；现有测试对该场景无断言，changes 形状/幂等口径不受影响。
- **行序**：upsert 命中即删旧插新（含 skipped 行），与 `concat+drop_duplicates(keep="last")`
  的行序逐场景一致（含「更新/跳过行移到末尾」的怪序）；多轮导出无 read_csv 反序列化
  dtype 漂移（更稳定）。
- **adopt_csv_dir 是 upsert 收编**（不删除、整行覆盖）：手工**编辑既有实体** CSV 的
  删行/缺列场景与旧「文件即状态」有差异（删除语义属 A5；手工**新增**文件如 A7 的
  COMPLIES_WITH 定稿流不受影响）。
- **指标系边索引映射**改用输入行 node_id 列表（旧实现用合并后帧的位置，稳定序下等价，
  非稳定序下旧实现有错位风险；此处为顺带修正，测试口径不变）。
- `test_crash_injection.py::test_manifest_valid_json_after_kill` 偶发超时 flake（进程击杀
  时序敏感，与本任务无交集；单跑/重跑均绿）。

## 待整合者同步（本任务不直接改）

- `docs/specs/cli.md`：模块表 `merge.py` 行、「通过 CSV merge 合流」、`merge_node_csv`/
  `merge_edge_csv` 签名小节 → 收敛为仓储 `apply(ChangeSet)`/`export_csv(dir)` 描述；
  「校验报告」小节的 import-delta.json 增量机制描述 → `take_changes()`。
- `docs/specs/metadata.md`：`record_merge_delta`/`take_merge_delta`/`import-delta.json`
  API 描述 → `metadata.repository`（`MetadataRepository`/`ChangeSet`/`classify_rows`）。
- `docs/specs/data-model.md` 与 `src/govio/graphmodel.py`（A3 生成器，本任务禁改）：
  CSV Conventions 中「`merge_edge_csv` 写盘前按此规范化列序」→ 改述为仓储
  `export_csv`/`apply` 行为（列序规则本身不变）。
- `AGENTS.md` 文件树：`cli/meta/` 下 `merge.py` 行删除、`metadata/` 增
  `repository.py`（元数据仓储 + ChangeSet）。
- `docs/task-plan.json` / `docs/roadmap.md` / `docs/specs/README.md`：整合者统一维护。

## 遗留

- `deleted` 分类桶已就位（恒空），删除语义二分与 Wave 依赖强制属 A5。
- `metadata/export.py` make_csv 老路径未动（不在范围；其产物可经 `adopt_csv_dir`
  进入仓储）。
