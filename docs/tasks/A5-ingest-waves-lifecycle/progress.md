# A5 progress：摄取波次 DAG 与分类增量（deleted 诚实 diff）

## 目标与结果

简报 §A5 三项全部落地：① Wave 1–4 依赖强制升为仓储层内核校验（`apply` 整批
校验先行 + 失败回滚 = 原子性）；② 分类 diff 键语义补强（Standard 容忍 pivot
动态列漂移，其余键语义已由 A3/A4 消费 graphmodel 声明）；③ 删除语义二分
（源侧事实范围内快照 diff 产生 `deleted`，治理决策永不自动删），deleted 仅进
import-report `changes` 计数（D5 方案 A），图中幽灵留待 `--mode rebuild` 清理。

## 提交序列

1. `08bb7ae` docs：FRD + design（Wave DAG 校验点、原子性机制、deleted 流转）
2. `9eaa38b` feat：仓库内核（Wave 校验 + 快照 deleted + 漂移容忍 + changes 四键）
   + steps 管线适配 + 全部测试（说明：Wave 校验与 deleted 语义在 `diff`/`apply`
   同一路径交织，拆开提交会产生测试不绿的中间态，故合并为一个可独立回滚的交付单元）
3. 本提交：progress + status

## 验收用例证据

| 验收 | 用例 | 证据 |
|---|---|---|
| ① Wave 违规报可读错误 | `test_wave_violation_metric_before_meta_reports_missing_wave` | 错误文案含「Metric（Wave 4）」「Wave 1 的 PhysicalTable、Col」「meta meta」（先 metric 后 meta） |
| ① 同上 | `test_wave_violation_complies_with_before_col` | 含「COMPLIES_WITH（Wave 3）」「Wave 1 的 Col」 |
| ② 同批部分失败不落半态 | `test_wave1_batch_partial_failure_leaves_no_half_state` | 5 实体批中 1 行 HAS_COLUMN 端点悬空 → `DanglingReferenceError`，snapshot 为空、take_changes 全零 |
| ③ 源侧事实消失 → deleted | `test_source_fact_snapshot_diff_counts_deleted`（单测）+ `test_source_fact_deletion_counts_deleted_and_graph_ghost_until_rebuild`（E2E） | 单测：counts.deleted==1、状态收缩、take_changes 计 1；E2E：drop 表 b 后 `changes.deleted`（PT/Col/HAS_COLUMN/OWNS 各 1，totals 4）、CSV 收缩、update 留幽灵、rebuild 清掉 |
| ③ 治理决策消失 → 不删 | `test_governance_decisions_never_auto_deleted`（单测）+ `test_governance_deletion_never_auto_deletes`（E2E） | 单测：RELATES_TO/Metric 不计 deleted 且状态保留；E2E：关系从源头移除后 CSV/图均保留、totals.deleted==0 |
| ④ 回归不减少 | 四门禁全绿 | 709 passed / 18 skipped（基线 694/18，+15 新增）；`test_meta_idempotent` 幂等回归、graphmodel golden（SUPERSEDES 字节未动）、A1 契约测试全绿 |
| ⑤ 四门禁 | 见下 | 全绿 |

补充语义用例：`test_cross_datasource_snapshot_keeps_other_namespace`（多源快照
互不干扰）、`test_wave1_structural_edges_retire_with_source_facts`（结构边随端点
同批退休）、`test_standard_diff_tolerates_pivot_column_drift`、
`test_standard_snapshot_deleted_is_entity_wide`、
`test_relates_to_diff_key_includes_relationship_type`、
`test_complies_with_diff_key_is_column_and_standard`、
`test_wave_prerequisites_satisfied_within_same_batch`（前置同批共现合法）、
`test_dangling_reference_rejected_with_readable_error`。

## 验证命令与结果

```
uv run --no-sync ruff check .        # All checks passed
uv run --no-sync ruff format --check .  # 126 files formatted（本任务改动已 format）
uv run --no-sync pytest tests/       # 709 passed, 18 skipped（含 tests/ 全量）
uv run --no-sync lint-imports        # Contracts: 5 kept, 0 broken
cp uv.lock.pypi uv.lock && git diff uv.lock   # 空（零依赖变更）
```

## 形状断言变更理由（D5 授权的唯一输出形状扩展）

`import-report.json` 的 `changes`（含 `totals`）三键 → 四键（+ `deleted`），
常量 `REPORT_CHANGE_KEYS = CHANGE_KEYS`；输入行分类三键口径不动
（`ROW_CATEGORY_KEYS`，`classify_rows`/`row_categories` 行为不变）。据此更新：

- `tests/test_repository.py` 多处 `take_changes()`/`report_changes()` 字典断言
  三键 → 四键（补 `"deleted": 0`）——断言对象就是被授权扩展的报告口径；
- `test_report_changes_excludes_deleted_bucket` → 重写为
  `test_report_changes_includes_deleted_count`（原断言「report 不含 deleted」与
  D5 方案 A 直接相反，语义随授权反转）；
- `test_classify_rows_keeps_three_key_report_caliber` → 更名
  `test_classify_rows_keeps_input_row_categories`（「report caliber」已四键，
  该测试锁定的是输入行三键口径，断言内容不变）。

## 非断言性用例输入调整（内核强制波及，断言不变）

- `test_supersedes_edge_serialization_matches_golden`：SUPERSEDES 应用现需
  Wave 1 前置 + 端点 Metric 节点（内核校验），改为随批提供前置节点并**仅锁
  SUPERSEDES.csv 字节**——`tests/golden/graphmodel/supersedes/` 文件集与字节
  **未动**（A3 成果保持），前置节点不进锁定范围。
- `test_repository_export_drops_legacy_stray_columns`（0.8.0 杂散列回归）：
  收编目录补 `PhysicalTable.csv`/`Col.csv` 夹具（RELATES_TO 应用的内核前置），
  断言逐字不变。

## 待整合者同步

1. `docs/specs/cli.md`「校验报告」：`changes` 口径三键 → 四键（+deleted）；
   补 Wave/引用完整性违规的可读错误路径（`❌ 摄取波次违规: …` / `❌ 引用完整性违规: …`）。
2. `docs/specs/metadata.md`：仓储 API 补 `apply` 的 Wave 1–4 依赖/引用校验与
   `diff` 的范围内快照 deleted 语义（源侧事实 vs 治理决策二分）。
3. `src/govio/graphmodel.py`（A.3 表）：wave 归属（`WAVE_ENTITIES`/`WAVE_PREREQS`）
   与删除语义二分（`SOURCE_FACT_ENTITIES`）本次声明在 `repository.py`（A5 禁改
   graphmodel），建议后续上收元模型单点；`dynamic_attrs` 已被消费（Standard 漂移容忍）。
4. `skills/govio-meta/SKILL.md`：changes 字段描述（现为「新增/更新/跳过数」）补
   deleted；补「源侧事实消失 → 仅报告计数 + rebuild 清幽灵；治理决策需人工定稿」。
5. `docs/task-plan.json` / `docs/roadmap.md` / `docs/specs/README.md` 由整合者统一更新。

## 已知缺口与边界

- `src/govio/metadata/export.py`（make_csv 老路径）不走仓储、不在可改范围，
  无 Wave 校验/删除语义（单一 TDS 全量管线，产物与 step 管线同契约）；
  如需内核强制覆盖，待整合者定夺收编路径。
- 多 workspace 共用仓储的 Standard 无数据源前缀可隔离，Standard 按「单 TDS
  治理库全量快照」语义（与 A4 的多项目隔离说明同限）。
- datasource_name 含点号会破坏命名空间首段推导（`qualify` 全限定标识本就约定
  数据源名不含点）。
- 治理边引用已删除的源侧事实时，import-report 的 `orphan_edges` 校验如实报
  fail（这是 D5「诚实」口径的级联信号；主动级联影响报告在 backlog B6）。
- pandas `fillna` downcast FutureWarning 为 A4 既有告警（基线即存在），未处理。
