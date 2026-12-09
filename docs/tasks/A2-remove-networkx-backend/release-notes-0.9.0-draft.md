# govio 0.9.0 release notes（草稿）

> **状态**：已发布（v0.9.0 @ 2026-12-09，[GitHub Release](https://github.com/chenxinma/govio/releases/tag/v0.9.0)；发版实测记录见 `docs/release.md` v0.9.0 节；A2 产出，与 A7 breaking 攒一次发版，决策 D1）。0.9.0 发版由 owner 按
> `docs/release.md` 执行：升版（pyproject/uv.lock/install/packaging 统一）、tag、四资产、
> GitHub Release、PyPI。发版时已按 release.md §5 补齐：资产 SHA256 表、`compare/v0.8.2...v0.9.0`
> 链接、安装步骤；本文的 breaking 清单与兼容性声明直接汇入 Release notes。

## 主线变更

### Breaking：图库后端裁剪（round8-A2）

图库后端去除 networkx，仅保留 **FalkorDB（服务端）** 与 **Ladybug（嵌入式）**，查询面收敛纯
Cypher（src/ 唯一的 `exec()` 调用点 `cmd_networkx` 随之删除）。networkx **库依赖保留**
（`observe visualize-relations` 的 `RelationVisualizer.to_networkx` 仍使用）。

| # | Breaking 项 | 影响与迁移 |
|---|---|---|
| A2-1 | `govio-cli onboard --gml-path` 旗标删除 | 使用该旗标的脚本需删除参数；networkx 后端不再可配 |
| A2-2 | `govio-cli onboard --backend networkx` 不再可选（choices 收窄 `ladybug`/`falkordb`） | argparse 直接报错；改用 `--backend ladybug` 或 `--backend falkordb` |
| A2-3 | `govio-cli query -c` 的 Python 模式删除（`cmd_networkx`/`exec()` 移除） | `-c` 只接受 Cypher（必须 MATCH 开头）；原 Python 查询脚本需改写为 Cypher |
| A2-4 | `NetworkXGraph` 公开导出删除（`from govio import NetworkXGraph` 失效） | 依赖该类的代码需迁移 FalkorDBGraph/LadybugGraph 或直接用 networkx 库 |
| A2-5 | `graph.networkx` 配置段废弃 | 存量配置**不做迁移/引导**，落到 `不支持的 backend: networkx` 校验报错（ValueError）；由用户重跑 `govio-cli onboard --backend ladybug` 重建配置（GML 数据不做转换） |

### Breaking：meta recommend 不直写定稿边（round8-A7）

| # | Breaking 项 | 影响与迁移 |
|---|---|---|
| A7-1 | `meta recommend` 不再产出 `COMPLIES_WITH.csv`（直写定稿边行为移除） | 产物为初稿 `recommendations_<schema>.csv`；人审后手工整理为 `COMPLIES_WITH.csv` 落 `--output`，走既有 `meta graph` 导入。依赖直写产物的脚本/流水线需改造 |
| A7-2 | `data_standard_recommend()` 公开签名移除 `csv_dir` 参数 | 调用方删除该实参 |
| A7-3 | `meta recommend` stdout 结尾提示语变更 | 「✓ 关系文件已生成」→ 初稿位置 + 定稿指引；依赖旧提示语的解析脚本需适配 |
| A7-4 | `--apply-directly` 逃生阀不引入不保留 | 该旗标从未在代码中存在，记录防误找（无旗标删除动作） |

## 兼容性声明

- **CLI 子命令与参数**：`onboard`（`--backend` 枚举、`--gml-path` 删除）、`query -c`（Python
  模式删除）见上表 breaking；其余子命令（`meta`/`observe`/`sql`/`backend`）参数零变化。
- **退出码**：不变（成功 0 / 失败 1 / 锁 5、6）。`query` 退出码契约中 Python exec 相关场景
  随行为删除（表见 `docs/specs/cli.md`）。
- **输出 JSON 结构**：`query` 输出契约（摘要行 + JSONL 文件）、`sql`/`observe` 系列形状零变化
  （A1 golden 契约测试锁定）。
- **node_id 规则 / CSV 格式 / assets 契约**：不变；assets 的 `names/node_names.md`
  （networkx JSON Lines）随 `AssetsGenerator` 分支删除不再生成，其余 `names/*.md` 不变。
- **配置**：`graph.backend` 枚举收窄为 `falkordb`/`ladybug`（见 A2-5）；`datasources` 段不变。

## 测试基线

- `uv run pytest tests/`：**659 passed / 18 skipped**（round8-A2 收尾；A2 测试迁移 Ladybug，
  15 个 networkx 专属用例随行为删除）。
- 门禁：`ruff check .` / `ruff format --check .` / `pytest tests/` / `lint-imports`（5 kept）全绿。

## 待发版时补齐（owner）

- 版本号统一升 0.9.0（`pyproject.toml`、`docs/specs/README.md`、packaging、install.md）。
- 资产 SHA256 表、`compare/v0.8.2...v0.9.0` 链接、安装步骤（release.md §5 模板）。
- round8 其余主线变更（A1 护栏/A3-A6 重构类）由整合者汇总进「主线变更」分组。
