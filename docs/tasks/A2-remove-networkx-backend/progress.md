# A2 networkx 后端裁剪 — progress.md

## 目标

图库后端去除 networkx，仅保留 FalkorDB（服务端）+ Ladybug（嵌入式）：删除
`graph/networkx_graph.py`、`graph/networkx_loader.py`、`skills/govio-query/reference-networkx.md`、
data-model.md「Graph Output」GML 小节；graph_factory / assets_generator / query（删
`cmd_networkx`=src/ 唯一 `exec()` 点）/ onboard / main / config / graph_ops / caliber（`.G` 分支）/
`__init__` 导出 / skills 路由逐分支拆除；15+ 测试文件 GML 后端迁 Ladybug；specs 同步；
breaking 清单（5 项，连同 A7 四项）落 release notes 草稿。networkx **库依赖保留**
（`observe_data/visualizer.py` 在用，pyproject/uv.lock 零依赖变更）。存量 `graph.backend: networkx`
不做迁移/引导（D2）。需求/设计：同目录 `FRD.md` + `design.md`（含测试迁移矩阵）。

## 改动清单

| 文件 | 改动 |
|---|---|
| `src/govio/graph/networkx_graph.py`、`networkx_loader.py` | **删除** |
| `src/govio/graph/__init__.py`、`src/govio/__init__.py` | 删 `NetworkXGraph` 导出（公开 API breaking） |
| `src/govio/core/graph_factory.py` | 删 networkx 分支，返回类型收窄 `FalkorDBGraph \| LadybugGraph` |
| `src/govio/core/assets_generator.py` | 删 `_generate_names_networkx`（node_names.md JSON Lines）与 metric 索引 networkx 分支、死代码 `_display_name` |
| `src/govio/cli/query.py` | 删 `cmd_networkx`（src/ 唯一 `exec()` 调用点），查询面纯 Cypher |
| `src/govio/cli/main.py` | `--backend` choices 收窄、删 `--gml-path`、`query -c` help 固定 Cypher、路由去 gml_path |
| `src/govio/cli/onboard.py` | `build_graph_config`/`onboard_graph_cli` 去 `gml_path`；`prompt_graph_config` 删 networkx 选项，select default networkx→**ladybug**（D-A2-1） |
| `src/govio/cli/config.py` | `_validate_backend` 枚举收窄 `["falkordb", "ladybug"]`（D2：存量 networkx 配置落既有 `不支持的 backend` ValueError） |
| `src/govio/cli/meta/graph_ops.py` | 删 networkx update/clear 路径与 `networkx_loader` 导入；`_update_graph`/`_clear_graph` 去不再使用的 `assets_dir` 参数 |
| `src/govio/cli/meta/commands.py` | 上述签名变更的 3 处调用点同步 |
| `src/govio/metadata/caliber.py` | 删 `_read_metric_networkx`/`_read_dimensions_networkx`，`read_metric_caliber` 只剩 `.query` 路径 |
| `src/govio/metadata/import_report.py` | 注释/文档串去 networkx（backend 值域 falkordb/ladybug/none） |
| `skills/govio-query/reference-networkx.md` | **删除** |
| `skills/govio-query/SKILL.md`、`skills/govio/SKILL.md` | 后端表/查询模板/名称解析/资源清单去 networkx 与 Python 查询模式 |
| `docs/specs/graph.md` | 删 NetworkXGraph 节 + NetworkX Loader（CSV→GML）节 |
| `docs/specs/config.md` | 配置样例/校验枚举收窄 + D2 存量说明；顺手修正陈旧「flat→nested 自动迁移」描述（代码仅存密码迁移，见「遗留」） |
| `docs/specs/cli.md` | 契约面去 `--gml-path`/`cmd_networkx`/Python exec 行；`_update_graph`/`_clear_graph` 签名同步 |
| `docs/specs/data-model.md` | 删「Graph Output」GML 小节 |
| `docs/specs/core.md`、`docs/specs/metadata.md` | 类型签名/分支描述收窄 |
| `AGENTS.md` | 文件树删 `networkx_graph.py`/`networkx_loader.py` 条目、后端表去 networkx 行、导出注释同步 |
| 测试 16 文件 | 见「迁移矩阵结果」 |
| `docs/tasks/A2-remove-networkx-backend/` | FRD.md + design.md + release-notes-0.9.0-draft.md + 本文 + status.json |

## 迁移矩阵结果（design.md §2 全表执行完毕）

| 文件 | 处置 | 结果 |
|---|---|---|
| `tests/test_graph_factory.py` | 删 4 个 networkx 用例 + `import networkx` | 余 5 用例（含 skip 的 falkordb 占位） |
| `tests/test_lazy_imports.py` | 导出串去 `NetworkXGraph`；HEAVY 保留 `"networkx"`（库级惰性导入护栏，networkx 库仍是依赖） | 全绿 |
| `tests/test_config_manager.py` | networkx 配置样例迁 ladybug；`validate_networkx`→`validate_ladybug`（同构） | 全绿 |
| `tests/test_assets_generator.py` | 删 `create_test_gml` + 3 个 networkx 用例（generate_all 覆盖归 falkordb 用例） | 全绿 |
| `tests/test_import_report.py` | `backend="networkx"`→`"ladybug"`（报告标签） | 全绿 |
| `tests/test_exit_codes.py` | 桩换 Ladybug（`query_with_columns`）；exec 失败刺激改后端异常（D-A2-4） | 退出码/双路断言逐条不变，全绿 |
| `tests/test_meta_idempotent.py` | 全链路迁 ladybug（`.lbdb`+代际）；快照改 LadybugGraph dump（剥 `_ID`/`_SRC`/`_DST`，实测两轮一致） | 幂等/计数/校验断言逐条不变，5 用例全绿 |
| `tests/test_caliber_cli.py` | 桩配置→ladybug | 全绿 |
| `tests/test_caliber_compare.py` | `test_read_metric_caliber_networkx`→`test_read_metric_caliber_by_code_and_id`（Cypher 打桩） | by_code/by_id/missing 三条断言逐条保留，全绿 |
| `tests/test_caliber_dimension_compare.py` | `_networkx_graph()` 删除，维度声明读取迁 Cypher 打桩 | `dimensions == [COUNTRY_DIM]` + conflict 链路断言逐条保留，全绿 |
| `tests/test_skill_cli_contract.py` | 桩配置→ladybug + 文档串 | **契约测试本体零改动**，golden 全绿 |
| `tests/test_onboard.py` | 交互工作流迁 ladybug（同构）；存量配置样例迁 ladybug | 全绿 |
| `tests/test_onboard_noninteractive.py` | 删 3 个 networkx 用例；`test_no_error_leaves_config_untouched` 失败刺激换 `falkordb port=abc`；help 期望去 `--gml-path` | 全绿 |
| `tests/regression/conftest.py` | 删 `nx_gml` fixture（`ladybug_db` 已有） | 全绿 |
| `tests/regression/test_query_cli.py` | 删 Q01–Q05（Python exec 行为随 `cmd_networkx` 删除，形状契约由 A1 golden 覆盖）；Q12/Q13 刺激串换 Cypher；ID 不重排 | 20 用例全绿 |
| `tests/regression/README.md` | 说明更新（Q01–Q05 删除注记保留） | — |

测试净变化：删 15 个 networkx 专属用例，其余同构迁移/改名；`test_lazy_imports` 的 `"networkx"`
条目为库级护栏保留。

## 验证命令与结果

```bash
uv run --no-sync ruff check .            # All checks passed!
uv run --no-sync ruff format --check .   # 124 files already formatted
uv run --no-sync pytest tests/ -q        # 659 passed, 18 skipped
uv run --no-sync lint-imports            # Contracts: 5 kept, 0 broken.
cp uv.lock.pypi uv.lock && git diff uv.lock   # 空（零依赖变更，uv.lock.pypi 未动）
```

grep 清零核对（`grep -rni "networkx|gml" src/ tests/ skills/ docs/specs/ AGENTS.md`）残留逐条：

| 残留 | 性质 |
|---|---|
| `src/govio/observe_data/core/visualizer.py`（4 处）、`docs/specs/observe-data.md`（2 处）、`docs/specs/cli.md` L25、`AGENTS.md` 树注释 | **视觉化库使用**（`RelationVisualizer.to_networkx`，networkx 库依赖保留） |
| `tests/test_lazy_imports.py` L12 | 库级惰性导入护栏（networkx 库仍是依赖） |
| `tests/regression/README.md` Q01–Q05 注记、`docs/specs/config.md` D2 存量说明 | 历史说明（标注删除/废弃事实） |
| `docs/specs/README.md` L14/L46 | **禁改文件**，见「待整合者同步」 |

## Breaking 清单（release notes 素材，随 0.9.0 与 A7 攒一次发版，D1）

落位：`docs/tasks/A2-remove-networkx-backend/release-notes-0.9.0-draft.md`（A2 五项 + A7 四项合并，
按 `docs/release.md` §5 结构成稿）：

1. `onboard --gml-path` 旗标删除。
2. `onboard --backend networkx` 不再可选（choices 收窄 ladybug/falkordb）。
3. `query -c` Python 模式删除（`cmd_networkx`/`exec()` 移除），查询面纯 Cypher。
4. `NetworkXGraph` 公开导出删除。
5. `graph.networkx` 配置段废弃：存量配置落 `不支持的 backend` 校验报错（D2，无迁移/引导代码）。

## 实现决策（design.md §4，均为 FRD 委托范围内）

- **D-A2-1**：交互向导 select default networkx→ladybug（后端收窄后必须换默认；ladybug 是简报点名的
  「天然的开发/测试默认后端」）。
- **D-A2-2**：`output_result` 位置键兜底/标量包装分支保留（函数契约），CLI 侧不再可达，不新造桩。
- **D-A2-3**：caliber 单测迁 Cypher 打桩而非真实 Ladybug（保持「打桩，不连真实图库」既有风格）。
- **D-A2-4**：`test_query_execution_failure_exits_one` 刺激改后端异常（Python 语法错随 exec 消失），
  退出码/文案断言不变；非法 Cypher ValueError 传播契约由 regression Q10 锁定。
- **D-A2-5**：release notes 草稿落任务目录，owner 发版时按 release.md §5 汇入并归档。
- **D-A2-6**：D2 原文执行——`_validate_backend` 枚举收窄即全部工作，无迁移/引导/专门错误指引。

## 遗留问题

- `docs/specs/config.md`「Auto-migration」的 flat→nested 条目为**既有陈旧描述**（`ConfigManager`
  现仅存密码迁移），本次顺手修正并注明；如有异议可由文档 owner 复核。
- `output_result` 的 `columns=None` 位置键兜底在 CLI 侧不再可达（两个 Cypher cmd 恒传列名），
  按 D-A2-2 保留函数分支未删。
- Windows 下 Ladybug 代际文件句柄偶发竞争由 `fsutil` 退避重试兜底（本次 meta_idempotent 迁移
  未观察到失败）。

## 待整合者同步

- `docs/specs/README.md`（禁改）：L14 `govio.graph` 行「Graph backends (NetworkX, FalkorDB, Ladybug),
  CSV loaders (bulk import + NetworkX CSV→GML)」→「Graph backends (FalkorDB, Ladybug), CSV loaders
  (bulk import)」；L46 后端表删 `networkx | Local graph backend` 行。
- `docs/roadmap.md`（禁改）：L163「A2 networkx 后端裁剪」待打勾/更新为已完成。
- 版本号升 0.9.0（pyproject/uv.lock/install/packaging 统一）随 D1 由整合者/owner 统一做；
  release notes 草稿见上，发版流程按 `docs/release.md`。
