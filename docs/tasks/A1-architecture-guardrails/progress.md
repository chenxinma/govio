# A1 架构安全网 — 进度记录

任务：round8 A1（import-linter 门禁 + ADR + skills↔CLI 契约 golden 测试）。
本文件为过程记录；需求真源 [FRD.md](FRD.md)，方案见 [design.md](design.md)。

## 目标

round8 重构（A2–A7 删除性/收敛性）期间架设三道护栏，保证架构约束与对外契约不回退：

1. import-linter 依赖契约进 CI（第四道门禁）；
2. ADR 机制 + 首批 3 篇历史决策补记；
3. 4 个 Agent API 的输出形状 golden 契约测试（改坏即红）。

不改任何运行时行为（`src/govio/**` 零改动）。

## 改动清单

| 文件 | 内容 |
|---|---|
| `docs/adr/TEMPLATE.md` | ADR 模板（标题/状态/背景/决策/后果 五段） |
| `docs/adr/ADR-001-csv-protocol-as-export-format.md` | CSV 协议→导出格式（含 FalkorDB 数值 ID 历史成因） |
| `docs/adr/ADR-002-ladybug-copy-on-write-generations.md` | Ladybug copy-on-write 代际指针（收编 specs/graph.md） |
| `docs/adr/ADR-003-query-pure-cypher.md` | 查询面移除 exec、收敛纯 Cypher（落地随 A2） |
| `.github/workflows/ci.yml` | 第四道门禁 `lint-imports` step |
| `pyproject.toml` | dev 依赖 `import-linter>=2.17,<3` + `[tool.importlinter]` 五组合约（覆盖 FRD 2.1 的 a/b/c） |
| `tests/test_skill_cli_contract.py` | 4 个 API 形状契约测试（25 例，离线可跑） |
| `tests/golden/` | golden 基准（见下） |
| `docs/tasks/A1-architecture-guardrails/{FRD,design,progress}.md` + `status.json` | 任务文档 |
| `uv.lock` + `uv.lock.pypi` | 仅因 import-linter 依赖再生（双源纪律） |

### golden 文件落位（`tests/golden/`）

```
tests/golden/
├── inputs/query_build_basic.json        # sql build 输入（skills JSON 请求格式）
├── sql_build_basic.sql                  # SQL 文本逐字节 golden（兼 A6 基线）
├── sql_caliber_results.schema.json      # caliber 单行 JSON 形状（JSON Schema）
├── observe_envelope.schema.json         # observe 信封族（$defs 分成功变体）
├── query_summary_line.pattern           # query 摘要行正则（命名组 path/rows/columns）
└── query_result_record.schema.json      # query JSONL 单记录形状
```

### 契约测试锁定点（只锁形状，不锁数据值 / networkx 专属行为）

- `sql build`：SQL 文本与 golden 逐字节（换行按 LF 归一，见下）；`-o` 时 stdout 空；
  坏输入退出码 1 + stderr 前缀契约（`错误：文件不存在：` / `错误：JSON 解析失败：` / `错误：SQL 组装失败：`）。
- `sql caliber`：stdout 单行 JSON，loads→dumps（ensure_ascii=True）往返逐字节；
  golden schema 锁 `{"results": [{metric,status,differences}]}` 键名/键序/类型/枚举；
  未知指标降级 unknown 退出 0；坏输入（缺 SQL / 缺 --metric / 文件不存在）退出 1。
- `observe` 系列：indent=2 JSON 信封族（success 必有；失败仅 success+error 两键 + stderr `❌` + 退出 1）；
  load（含 `-o` 的 output_file、`--memory` 的 source_tables）、info --name、release（message / released+count）、
  chart（output）、compare（schema/data 两对象）；`-o` 文件为 records 数组。observe 面用真实 DuckDB 夹具。
- `query`：摘要行过 golden 正则（命名组 path/rows/columns）；JSONL 文件行数=rows、每行键集=columns、
  单记录过 schema；行数 ≤50 内联一行、60 行只有摘要行；空结果 `Data not found.` 不写文件；
  错误双路（stdout 原文 + stderr `❌` 行）退出 1。query 面打桩 Ladybug 图接口（与后端解耦，
  不依赖 `tests/regression/` 的 GML 夹具，A2 迁移夹具时本文件零改动）。

**逐字节比较的换行归一说明**：git `core.autocrlf=true` 下 Windows 工作区文本为 CRLF，
golden 与实际输出的比较统一归一到 LF 后逐字节比对（`_lf()`；`-o` 文件写入经平台换行翻译同理）。
LF 平台（CI）上即为原始逐字节比较。

## 验证命令与结果（2026-12-09，Windows，worktree 内）

| 命令 | 结果 |
|---|---|
| `uv run --no-sync ruff check .` | All checks passed! |
| `uv run --no-sync ruff format --check .` | 123 files already formatted |
| `uv run --no-sync pytest tests/` | **665 passed, 18 skipped**（640 存量 + 25 新增全绿；skip 为 integration 标记用例） |
| `uv run --no-sync lint-imports` | Contracts: 5 kept, 0 broken |
| `uv run --no-sync pytest tests/test_skill_cli_contract.py` | 25 passed |

lint-imports 明细：observe_data tools→core 单向 KEPT / cli 四包不得反向 import KEPT /
core→metadata KEPT / metadata→core·graph KEPT / graph→core·metadata KEPT。

## 反向验证记录（改坏形状 → 红 → 还原 → 绿）

| # | 破坏点 | 红的用例 | 还原后 |
|---|---|---|---|
| ① | `src/govio/cli/query.py` 摘要行 `"rows:"` 改 `"rows="` | `test_query_summary_line_and_jsonl_match_golden`、`test_query_large_result_file_only` 共 2 红（golden 正则不匹配） | `git checkout -- src/govio/cli/query.py`，25 全绿 |
| ② | `src/govio/cli/sql.py` caliber 顶层键 `{"results": ...}` 改 `{"result": ...}` | `test_sql_caliber_single_line_json_matches_golden_shape`、`test_sql_caliber_unknown_metric_degrades_to_unknown` 共 2 红（golden schema ValidationError + 键序断言） | `git checkout -- src/govio/cli/sql.py`，25 全绿 |

验证后 `git status src/` 干净，`src/govio/**` 零改动。

## uv.lock 双源收尾

1. `uv sync --group dev` 装环境（lock 被改写成镜像源，属预期）；
2. 全部门禁用 `uv run --no-sync ...` 跑（不再触碰 lock）；
3. 最后一步 `env -u UV_DEFAULT_INDEX uv lock`（本机离线缓存不足，需在线解析，实际 8m38s 完成）→
   `cp uv.lock uv.lock.pypi` → `git diff uv.lock` 复核：仅新增 import-linter/grimp 等包、
   82 个 registry 全为 `https://pypi.org/simple`、文件 URL 全为 `files.pythonhosted.org`，
   `mirrors.aliyun.com` 出现 0 次，`cmp uv.lock uv.lock.pypi` 逐字节一致；
4. `uv.lock` 与 `uv.lock.pypi` 一起提交。

## 待整合者同步

- 本任务禁改 `docs/task-plan.json` / `docs/roadmap.md` / `docs/specs/README.md`；
  A1 完成状态请整合者按 `status.json` 收录（无 specs 变更：本任务无运行时/技能行为变化）。
- A2 实施注意：`tests/test_skill_cli_contract.py` 与 golden 已避开 networkx 专属行为
  （exec/位置键/GML 文案），A2 删除 networkx 后本套件零改动；import-linter 合约以
  round8 现状为基线，A2 删模块只会减少边、不会破约。
- A6 注意：`tests/golden/sql_build_basic.sql` 即「golden SQL 逐字节锁定」基线文件。
