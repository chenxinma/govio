# Release note 草稿 · v0.9.4（round11）

> 状态：**草稿**，待 owner 合并后升版并发布。round11 四个 PR 已全部落 main（PR #41 直合 + PR #45 收口）。
> 发布纪律见 `docs/release.md`；四资产与升版清单见同目录 `checklist-0.9.4.md`。

## 标题建议

`govio 0.9.4 — 失败可见性：meta rel 严格校验、导入报告诚实化与 --only 增量、query 错误可读化`

## 亮点（round11 Q1–Q4）

- **meta rel 表引用严格校验（Q1）**
  - 全限定名契约（`<datasource>.<schema>.<table>`）写进 schema 与技能文档；缺前缀时按唯一后缀自动补全（`schema.table` / 裸 `table` 均可，补全只在内存、不动用户文件，成功时汇总告警示例映射）
  - 0/多候选不猜：报错列候选并**退出码 1**；**0 条有效关系不再写盘**（此前会落仅表头的空 CSV 并打印「0 个关系」退 0 的假成功）
  - 两份 JSON Schema 收紧四项：全限定名 `pattern`、`derived` 禁 `source_tables`、`atomic source_tables minItems: 1`、`effective_from` 真正按 `format: date` 校验（`FormatChecker`）
- **导入报告诚实化 + `--only` 增量（Q2）**
  - `import-report.json` 升 `report_version: 2`：新增 `applied`（本次真正写入图的行数，取自本轮 `--output` 目录实读）与 `graph_state`（写图后实测各节点/边类型计数）；`changes` 明确为仓储视角增量，**`skipped` ≠ 未写入图**
  - 新增 `meta graph --only <Entity,...>`：只刷指定实体（如 3 条边不再重导 13 表/116 列/6 指标），端点必须在现图中存在（否则图零改动退 1），并跳过 assets 重生成
  - FalkorDB 端点探测两态化：`id(n)` 返回数字内部 id 时判「无法可靠校验」而非「端点缺失」，避免误报
- **query 错误可读化（Q3）**
  - 非法 Cypher 不再甩 Python traceback：stderr ≤2 行「❌ 查询失败: <原因>」+ 可操作提示（保留字别名 / 标签或边类型不存在 / 属性名拼错），stdout 干净，退出码仍为 1
  - 后端方言自适应探针（Ladybug `label(n)`/`label(r)`、FalkorDB `labels(n)`/`type(r)`）；`GOVIO_DEBUG=1` 输出完整栈帧，完整异常始终入 `~/.govio/logs/query_*.log`
- **meta rel --datasource（Q4）**
  - `--datasource <name>` 时 `schema.table` / 裸 `table` 在指定数据源作用域内**确定性解析**（精确 → `<ds>.<ref>` → 仅该源内后缀唯一），不再依赖全局后缀猜测
  - 跨数据源矛盾、数据源不存在、缺 `Datasource.csv` 一律报错退 1；不带旗标行为与之前一致

## 一并列出：0.9.3（PyPI-only，无 GitHub Release）

0.9.3 于 2026-12-23 直发 PyPI，未打 tag、未发 Release（owner 决定跳过，Release 线 `v0.9.2` → `v0.9.4`）。为免只看 GitHub Release 的用户漏掉，这两项能力在此一并列出：

- **凭据单点化**：`crypto.extract_and_encrypt` / `resolve_credential` 收敛为单点；observe 执行链与 import-schema 链改用 SQLAlchemy URL 对象建连，运行期不再出现明文密码 URL 字符串；修复 `onboard --password` 特殊字符（`@ : / # %`、非 ASCII）不编码拼 URL 的 bug
- **连接测试标准化**：新增 `src/govio/dbtest.py` 的 `test_connection`（四源可测、永不抛出、一行脱敏消息）、`DatabaseManager.ping`、`onboard --test-datasource`（只测不落盘）、交互流添加数据源后即测

## 行为变更提示（升级前请读）

1. `meta rel` 任一表引用无法解析 → **整份失败**（不再部分导出、不静默丢边），退出码 1；0 条有效关系也退 1 且不动既有 `RELATES_TO.csv`
2. 两段式表名在 schema 侧仍被拒（`pattern` 严格）；CLI 侧宽容补全并告警，建议直接改写文件为全限定名；有数据源上下文时用 `--datasource` 更确定
3. `meta graph --only` 与 `--mode rebuild/clear` 互斥；`--only` 不重生成 assets
4. 非法 Cypher 失败输出由「双路（stdout 原文 + stderr ❌）」收紧为 **stderr-only**，按 stdout 判失败的调用方请改读退出码 + stderr
5. `effective_from` 为 `""` 现在非法（未取值请写 `null`）；`atomic` 指标必须至少有一张来源表

## 安装 / 升级

```bash
# wheel 直装（Release 资产）
uv tool install --from ./govio-0.9.4-py3-none-any.whl govio --force
# 或 PyPI
uv tool install --upgrade govio
# 自检
govio-cli -V   # 应输出 0.9.4
```

## 测试基线

- `pytest tests/` → **1045 passed / 41 skipped**（round10 基线 945/37；integration 用例默认 skip，`GOVIO_REAL_DB=1` / `GOVIO_REAL_FALKORDB=1` 才跑）
- CI 双平台（ubuntu-latest / windows-latest）矩阵 + ruff check/format + CodeQL + GitGuardian 全绿
