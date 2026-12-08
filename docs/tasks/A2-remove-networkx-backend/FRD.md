# A2 功能需求文档：图库后端裁剪（去除 networkx，仅保留 FalkorDB + Ladybug）

> 本文件是 govio 仓库改动任务的**功能需求文档（FRD）**，自包含、可直接作为实施输入。
> 归属：round8 实施简报 §A2（`docs/plans/2026-12-07-round8-implementation-brief.md`），
> 影响清单以讨论稿附录 §7 三张表为准（`docs/plans/2026-12-07-architecture-optimization-discussion.md`）。

## 1. 背景与目标

图库三后端中 networkx（GML 文件 + Python exec 查询）实际使用率极低，且是 src/ 唯一的
`exec()` 调用点。2026-12-07 已决（附录 §7）：**裁 networkx，保留 FalkorDB（服务端）与
Ladybug（嵌入式）两个 Cypher 后端**。本任务完成删除/拆除/测试迁移/文档同步，行为
breaking 随 0.9.0 与 A7 攒一次发版（决策 D1）。

## 2. 范围（附录 §7 三张表）

### 删除

| 目标 | 说明 |
|---|---|
| `src/govio/graph/networkx_graph.py` | NetworkXGraph 后端 |
| `src/govio/graph/networkx_loader.py` | CSV→GML 装载器（含 incremental 合并） |
| `skills/govio-query/reference-networkx.md` | NetworkX Python 查询参考 |
| `docs/specs/data-model.md`「Graph Output」GML 小节 | GML 产物契约废弃 |

### 修改（逐一分支拆除）

| 目标 | 变更 |
|---|---|
| `core/graph_factory.py` | 删 networkx 分支（剩 falkordb/ladybug 两分支） |
| `core/assets_generator.py` | 删 NetworkX 名称生成分支（node_names.md JSON Lines） |
| `cli/query.py` | 删 `cmd_networkx`（src/ 唯一 `exec()` 点），查询面纯 Cypher |
| `cli/onboard.py` / `cli/main.py` | 删 `--backend networkx`、`--gml-path`、交互选项 |
| `cli/config.py` | 删 `graph.networkx.gml_path` 校验（枚举收窄为 falkordb/ladybug） |
| `cli/meta/graph_ops.py` | 删 networkx update/clear 路径 |
| `metadata/caliber.py` | 删 `read_metric_caliber` 的 `.G` 分支（只剩 `.query` 路径） |
| `src/govio/__init__.py` / `graph/__init__.py` | 删 `NetworkXGraph` 导出 |
| `skills/govio/SKILL.md`、`skills/govio-query/SKILL.md` | 路由与查询说明去 networkx / Python 查询模式 |
| specs | graph.md、config.md、cli.md、data-model.md、core.md、metadata.md、AGENTS.md 树 |

### 保留

- **networkx 库依赖不动**：`observe_data/core/visualizer.py`（`RelationVisualizer.to_networkx`）
  仍用 `nx.DiGraph`；`pyproject.toml`、`uv.lock` 零依赖变更。
- `import_report.py` 的 backend 字段枚举说明去 networkx（值域随导入路径收窄为
  falkordb/ladybug/none）。

## 3. 存量配置策略（D2 已拍板，不得自创迁移）

`graph.backend: networkx` 的存量配置**不做任何迁移/引导支持**：随校验枚举收窄自然落到
既有报错 `不支持的 backend: networkx`（ValueError，`ConfigManager.validate` / `query` 双路
既有文案）。不做 GML→lbdb 转换、不加专门错误指引；用户重置由 owner 线下引导
（`onboard --backend ladybug`）。

## 4. Breaking 清单（D1：与 A7 合并一次 0.9.0 发版）

1. `govio-cli onboard --gml-path` 旗标删除。
2. `govio-cli onboard --backend networkx` 不再可选（choices 收窄为 ladybug/falkordb）。
3. `govio-cli query -c` 的 Python 模式删除（`cmd_networkx`/`exec()` 移除），查询面纯 Cypher。
4. `NetworkXGraph` 公开导出删除（`from govio import NetworkXGraph` 失效）。
5. `graph.networkx` 配置段废弃：存量配置落到 `不支持的 backend` 报错（见 §3）。

以上连同 A7 的 4 项 breaking，按 `docs/release.md` §5 约定落 release notes 草稿
（本任务不升版本号，0.9.0 发版由 owner 按 release.md 执行）。

## 5. 测试要求

- 15+ 测试文件（含 `tests/regression/`）的 GML/networkx 测试后端迁移至 Ladybug 嵌入式
  （`.lbdb` + 代际指针）或 Cypher 打桩；断言语义不变（迁移矩阵见 design.md）。
- `tests/test_skill_cli_contract.py` 的 query 契约（打桩 Ladybug 接口）必须保持全绿。
- caliber 相关测试若用 `.G`/networkx 图，迁 Cypher（`.query`）路径后断言不得变。
- networkx 专属行为测试（Python exec、GML 不存在等）随行为删除而删除。

## 6. 验收清单（简报 §A2）

- [ ] 全仓无 networkx **后端**引用（visualizer 的库使用除外）：
      `grep -ri networkx src/ tests/ skills/ docs/specs/` 逐条核对清零或仅剩视觉化/历史说明
- [ ] 测试全绿（Ladybug 后端）+ `ruff check .` + `ruff format --check .` + `pytest tests/`
      + `lint-imports` 四门禁
- [ ] breaking 清单进 release notes 草稿
- [ ] specs 同步（graph/config/cli/data-model/AGENTS 树）；`docs/specs/README.md` 与
      `docs/roadmap.md` 禁改，所需改动写入 progress.md「待整合者同步」

## 7. 明确不做（范围纪律）

- 不动 networkx 库依赖（visualizer 在用）；不重写 visualizer。
- 不做存量配置迁移/引导（D2）；不升版本号（D1，owner 线）。
- 不改 `docs/specs/README.md`、`docs/roadmap.md`（整合者统一维护）。
- 不做 GraphSink 抽象（方向 A，backlog）；不做任何新增能力（全局约束①）。
