# A2 设计：networkx 后端裁剪 — 实施设计

> FRD 见同目录 `FRD.md`。本文记录拆除顺序、测试迁移矩阵与实现决策。

## 1. 拆除顺序（增量提交单元）

1. **删后端源码 + 各分支拆除**（一个提交）：`networkx_graph.py`、`networkx_loader.py`
   删除；graph_factory / assets_generator / query / onboard / main / config / graph_ops /
   caliber / import_report / 两个 `__init__.py` 逐分支拆除。
2. **测试迁移**（按文件批多次提交）：见 §2 矩阵。
3. **specs / AGENTS / skills 文档**（一个提交）。
4. **release notes 草稿 + progress.md + status.json**（收尾提交）。

门禁全程 `uv run --no-sync ...`；提交前 `cp uv.lock.pypi uv.lock && git diff uv.lock`（应空）。

## 2. 测试迁移矩阵

| 文件 | 现状（networkx/GML） | 处置 | 断言变化 |
|---|---|---|---|
| `tests/test_graph_factory.py` | networkx 分支 4 用例（建图/GML 缺失/缺配置/缺 gml_path） | 删 4 用例 + `import networkx`；其余后端用例保留 | 无（随分支删除） |
| `tests/test_lazy_imports.py` | 公开 API 解析含 `NetworkXGraph` | 导出串删 `NetworkXGraph`；HEAVY 的 `"networkx"` **保留**（库级 lazy-import 护栏，networkx 库仍是依赖） | 无 |
| `tests/test_config_manager.py` | networkx 配置样例 + `validate_networkx` | 样例迁 ladybug；`validate_networkx` → `validate_ladybug`（valid/invalid 同构） | 无（同构迁移） |
| `tests/test_assets_generator.py` | `create_test_gml` + networkx schema/names/generate_all 3 用例 | 删 helper + 3 用例（`generate_all` 已由 falkordb 用例覆盖）；去 nx/NetworkXGraph 导入 | 无（分支删除） |
| `tests/test_import_report.py` | `backend="networkx"` 报告标签 | → `"ladybug"` | 仅标签值 |
| `tests/test_exit_codes.py` | `StubNetworkXGraph` + Python exec 刺激 | 桩换 Ladybug（`query_with_columns`）；成功/空结果/缺参用例刺激换 Cypher；exec 失败 → 后端异常抛出 | 退出码/双路文案断言逐条不变 |
| `tests/test_meta_idempotent.py` | GML 全链路（cmd_graph→build_graph→nx.read_gml 快照） | 后端迁 ladybug（`.lbdb` + 代际）；快照改 LadybugGraph dump（见 §3）；stdout 文案换 ladybug 对应款 | 幂等/计数/校验断言逐条不变 |
| `tests/test_caliber_cli.py` | 默认桩配置 `backend=networkx` | → `"ladybug"`（GraphFactory 已打桩，值不参与执行） | 无 |
| `tests/test_caliber_compare.py` | `test_read_metric_caliber_networkx`（`.G` 打桩） | 迁 `.query` Cypher 打桩（同既有 `test_read_metric_caliber_cypher` 风格） | by_code/by_id/missing 三条断言逐条保留 |
| `tests/test_caliber_dimension_compare.py` | `_networkx_graph()` + 维度声明读取 | 迁 Cypher 打桩（DIMENSION_USED/REFERS_COLUMN/Metric 行） | `dimensions == [COUNTRY_DIM]` + conflict 链路断言逐条保留 |
| `tests/test_skill_cli_contract.py` | 桩配置 networkx + 文档串提 networkx | 配置 → `"ladybug"`；文档串更新 | **契约测试本体零改动**（golden 全绿） |
| `tests/test_onboard.py` | networkx 交互工作流 + 2 处存量配置样例 | 工作流迁 ladybug 交互（同 falkordb 工作流同构）；样例迁 ladybug | 配置落盘断言同构迁移 |
| `tests/test_onboard_noninteractive.py` | 3 个 networkx 用例 + `--gml-path` help 期望 | 删 3 用例；`test_no_error_leaves_config_untouched` 失败刺激换 `falkordb port=abc`；help 期望去 `--gml-path` | 无 |
| `tests/regression/conftest.py` | `nx_gml` fixture | 删 fixture（`ladybug_db` 已有） | 无 |
| `tests/regression/test_query_cli.py` | Q01–Q05（Python exec 行为） | 删 Q01–Q05；Q12/Q13 刺激串换 Cypher | 行为删除；输出形状契约由 A1 golden + Q06–Q14 覆盖 |
| `tests/regression/README.md` | 双后端说明 | 更新为 Ladybug 单后端 | 无 |

## 3. test_meta_idempotent 快照方案（实测验证）

Ladybug `MATCH (n) RETURN n` 返回属性字典（含 `_LABEL` 与内部 `_ID`），
`MATCH (a)-[r]->(b) RETURN a, r, b` 返回端点 + 边字典（含 `_SRC`/`_DST`/`_ID`）。
`_ID`/`_SRC`/`_DST` 是存储内部指针，**跨代（copy-on-write 新 gen 文件）不稳定**，快照前
剥除；节点键 `(label, id)`、边键 `(src_label, src_id, rel_label, dst_label, dst_id)`，
属性值 `_norm_attrs` 归一（NaN→空串）。已实测：import → copy+upsert 两轮快照一致。

## 4. 实现决策

| # | 决策 |
|---|---|
| D-A2-1 | onboard 交互向导 `prompt_graph_config` 的 select `default` 由 networkx 改 **ladybug**（后端收窄后必须换默认；ladybug = 讨论稿附录 §7 指定的"天然的开发/测试默认后端"） |
| D-A2-2 | `output_result` 的位置键兜底/标量包装分支保留（函数契约），但 CLI 侧不再可达（两个 Cypher cmd 恒传列名）；不为其新造桩用例——regression Q01/Q02（唯一刺激面）随 exec 删除 |
| D-A2-3 | caliber 单测迁 **Cypher 打桩**而非真实 Ladybug：保持文件既有"打桩，不连真实图库"风格；真实 Ladybug 全链路由 regression Q06–Q11 与 test_meta_idempotent 覆盖 |
| D-A2-4 | `test_query_exec_failure_exits_one`：Python 语法错刺激随 exec 消失，改后端异常抛出（RuntimeError/OSError），退出码 1 + `查询执行失败` 双路断言不变；非法 Cypher ValueError 传播契约由 regression Q10 锁定 |
| D-A2-5 | release notes 草稿落 `docs/tasks/A2-remove-networkx-backend/release-notes-0.9.0-draft.md`（A2 五项 + A7 四项合并），owner 0.9.0 发版时按 `docs/release.md` §5 汇入 GitHub Release notes 并归档 |
| D-A2-6 | `ConfigManager._validate_backend` 枚举收窄为 `["falkordb", "ladybug"]`，存量 `graph.backend: networkx` 自然落既有 `不支持的 backend` ValueError（D2 原文执行，无迁移/引导代码） |

## 5. 风险

- `test_meta_idempotent` 的 ladybug 写路径带 advisory 锁与代际 GC，Windows 下文件句柄
  竞态由 `fsutil` 退避重试兜底（既有 T6 修复）；若仍偶发失败需按锁语义处理而非放宽断言。
- specs README / roadmap 的 networkx 残留属整合者维护面，不改文件，写入 progress.md
  「待整合者同步」。
