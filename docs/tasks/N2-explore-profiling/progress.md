# N2 progress：observe profile 画像驱动逆向（issue #31）

## 过程

1. 通读 FRD（`docs/tasks/N2-explore-profiling/FRD.md`）、AGENTS.md、`src/govio/observe_data/core/explorer.py`（零回归对象）、`src/govio/cli/observe.py`（I1/J2 退出码契约 `_fail`）、`sql_guard.py`、`observe_store.py`；核对 `tests/test_explorer.py` / `tests/test_exit_codes.py` / `tests/test_lazy_imports.py`（pandas 不得进启动路径）作为基线。
2. FRD 未决的 5 点输出契约歧义 + 1 个编辑边界问题一次性 interview_request 父代理裁决（见下「裁决记录」），实现严格按裁决执行。
3. 新增 `src/govio/observe_data/core/profiler.py`（`DataFrameProfiler` / `resolve_max_rows` / `infer_logical_type`），**不改 explorer.py**；`src/govio/cli/observe.py` 新增 `cmd_profile` + `profile` 子命令装配（profiler 在 `cmd_profile` 内惰性导入，符合启动路径惰性导入护栏）。
4. 新增 `tests/test_observe_profile.py` 40 用例；门禁三连 + `lint-imports`（CI 第四道门禁）全绿。
5. 文档同步：`docs/specs/observe-data.md`（DataFrameProfiler 全节 + core 表 + CLI 表）、`docs/specs/cli.md`（限裁决允许的两处行级）、`AGENTS.md`（仅 CLI 速查行）、`skills/govio-observe/SKILL.md`（子命令总览 + profile 详解节 + description 列表）、FRD §7 补 cli.md。

## 裁决记录（父代理 2026-12-15，interview_request，全部照推荐项 A）

1. **fk_fanout 范围**：只对严格命名口径 FK 候选列出扇出证据——列名以 `_id` 结尾或整列名 `id`（大小写不敏感）；**不动** explorer.infer_foreign_keys 现有 `endswith(("_id","id"))` 口径（会误纳 grid 类列），profile 侧独立实现严格口径。命名筛选只圈输出范围、不是结论，输出不写「这是 FK」字样。
2. **类型字段语义**：`dtype` = 值推断逻辑类（integer/float/string/boolean/decimal/datetime/date/mixed/empty）；`inferred_type` = SQL/DDL 类型名（长度/精度并入，如 `varchar(3)`/`numeric(5,2)`/`timestamp`）；`string_length {min,max}` 仅字符串列、`precision_scale {precision,scale}` 仅数值列，否则 null。
3. **enum_values**：模块常量 `MAX_ENUM_VALUES=20`；0 < cardinality ≤ 20 时输出 `[{"value","count","ratio"}]`（count 降序、同 count 按值升序；NULL 不入枚举，`ratio = count/scanned_rows`），否则 null。
4. **组合证据标注**：表级字段 `pair_evidence_skipped: bool` **恒输出**（false 正常；true = 列数超 50，不出复合候选键与多列决定子，单列证据照出），消费端契约稳定优先。
5. **cli.md 越界许可**：允许补 `docs/specs/cli.md` 两处行级改动（observe 子命令表 + 退出码契约表各一行），并把 cli.md 补进 FRD §7 文档同步表；除此之外不动 cli.md。

实现方列明、父代理确认的其余语义（无异议按此实现）：

- `max_group_ratio` = FD 支持度阈值（决定子 distinct 组数/扫描行数 ≤ 阈值，默认 0.5），非输出指标；
- 截断样本证据 `truncated: true` + `confidence = 0.5`，全量精确成立 1.0；
- 模块常量照 Shape：`MAX_KEY_SIZE=2`、`MAX_DETERMINANT=2`、`MAX_COLUMNS_FOR_PAIRS=50`、`MAX_GROUPS=100_000`；
- 候选键只报**最小**键（MAX_KEY_SIZE=2 下不剔会把含唯一列的所有列组都报成键超集）；
- 常量列两边都不参与 FD（决定子与被决定均剔除，保守覆盖「常量列不报」）；
- 含 NULL 决定子不报（FRD 明文）；被决定列的 NaN 计为一个值参与违例判定；
- 组合决定子 token `explore:fd=a,b->c`；fanout 按非 NULL 值分组，`max_group_ratio = max_group_size / scanned_rows`。

## 关键实现取舍

- **FD 精确推断**（`DataFrameProfiler._functional_dependencies`）：对决定子先 `groupby(...).ngroup()` 取组，再 `groupby(gid).nunique(dropna=False)` 一次算出所有列的违例组矩阵（组内取值不唯一即违例组）；过滤顺序为 含 NULL/常量列（列预筛）→ 键与键超集（组数 == 扫描行数，显式剔除，`--max-group-ratio 1.0` 下也不会漏）→ 支持度（组数/行数 ≤ 阈值）→ 无违例组才报 → 非最小决定子剔除（真子集违例矩阵缓存复用）。全列违例矩阵按决定子缓存，最坏 O(列数²) 次 groupby、默认扫描 ≤ 1000 行。
- **MAX_GROUPS**：决定子组数超 100_000 时只评前 N 组（ngroup 序），该决定子产生的 FD 条目 `truncated: true` + `confidence 0.5`，`determinant_groups` 记实际评定组数。
- **行数上限**：`GOVIO_OBSERVE_PROFILE_MAX_ROWS`（默认 1000）在 `cmd_profile` 调用时经 `resolve_max_rows()` 解析（非法值回落默认 + logging.warning）；超限只对前 N 行画像（`df.head(N)` 受控截取），表级 `truncated: true`，全部证据 `confidence = 0.5`，键/FD/扇出条目另带 `truncated: true`，`row_count`（全表）/`scanned_rows`（实际扫描）如实标注。画像只读 ObserveStore parquet，不触达源库。
- **0 行扫描**：三个推断证据数组（candidate_keys/functional_dependencies/fk_fanout）为空——0 行下唯一性/FD 是空洞成立，不作证据输出；列级计数证据照出。
- **JSON 安全**：numpy/pandas 标量经 `_json_value` 转 Python 原生（Timestamp/Decimal 转字符串）；比率统一 round 6 位，token 字符串取自同一舍入值（如 `explore:null_rate=0.0`）。
- **fd token / evidence 格式**：`explore:unique`、`explore:fd=zip->city`（复合 `explore:fd=a,b->c`）、`explore:null_rate=0.0`、`explore:cardinality=40`、`explore:fanout=order_id`。
- **零回归**：explorer.py 未改动，explore 输出与 FK 推断语义原样；`tests/test_explorer.py`、`tests/test_exit_codes.py` 全绿。

## 验证记录

- `uv run ruff check .` → All checks passed!
- `uv run ruff format --check .` → 134 files already formatted（新文件先经 `uv run ruff format .` 归一）
- `uv run pytest tests/` → **790 passed, 21 skipped**（含 `tests/test_observe_profile.py` 40 个新用例；既有 explore 用例零回归：`tests/test_explorer.py` 6 个 + `tests/test_exit_codes.py` 全绿）
  - 本机 MSYS bash 下 `uv run pytest` 报 `Failed to canonicalize script path`（uv 对 .venv Scripts 入口的路径怪癖），用等价的 `uv run python -m pytest tests/` 执行，结果一致。
- `uv run lint-imports`（CI 第四道门禁）→ Contracts: 5 kept, 0 broken（profiler.py 纯 core 内新增，无跨包新边）。

## 测试覆盖（tests/test_observe_profile.py，40 用例）

- 候选键：单列正例 / 复合列组正例（单列均不唯一）/ NULL 破坏唯一（单列+列组）/ 键超集不报 / 0 行不出证据
- 精确 FD：正例（含 `explore:fd=zip->city` token 与 determinant_groups）/ 有违例组不报 / 支持度不足不报且 `--max-group-ratio` 提高后报 / 含 NULL 决定子不报 / 常量列两边不报 / 键与键超集不报 / 非最小决定子不报 / 复合决定子 `explore:fd=a,b->c` / MAX_GROUPS 截断置 truncated+0.5
- 列级：NULL 率/token、cardinality、enum_values 结构与排序与 NULL 排除、高基数为 null、integer/string/float/decimal/boolean/datetime 类型与长度/精度推断
- 扇出：严格命名口径（id/order_id 出、city 不出）、非 NULL 分组、max_group_size/distinct_group_count/max_group_ratio
- 行数上限：默认 1000 截断（truncated/confidence/行数标注）、未超限不截断、环境变量生效、非法值（abc/0/-5/2.5）回落默认并告警、未设置取默认
- 组合上限：51 列 `pair_evidence_skipped: true` 且无组合证据、50 列内报复合键
- 输出契约：成功 JSON 信封与表级字段全集、DataFrame 不存在退出码 1（stdout `{success:false,error}` + stderr ❌、stdout 无 ❌）、`--max-group-ratio` 越界退出码 1、环境变量截断端到端、evidence token 正则全量断言

## 交付物

- 代码：`src/govio/observe_data/core/profiler.py`（新增）、`src/govio/cli/observe.py`（cmd_profile + 子命令装配）
- 测试：`tests/test_observe_profile.py`（新增 40 用例）
- 文档：`docs/specs/observe-data.md`、`docs/specs/cli.md`（两处行级）、`AGENTS.md`（CLI 速查行）、`skills/govio-observe/SKILL.md`、FRD §7（补 cli.md）
- 本文件 + `status.json`

---

## PR #33 评审修复记录（2026-12-15，按 owner 评审意见 + 父代理裁决口径）

背景：PR #33（issue #31）合并后被撤销，分支 `feat/issue-31-explore-profiling` 保留全部代码；本节记录按评审「风险 8 条（2 中 + 5 低 + 1 信息）+ 缺测试 8 项」逐条修复，修完重新提交。裁决口径（父代理已定，照做）如下，与上文首次实现记录冲突处以本节为准。

### 裁决口径（父代理 2026-12-15）

1. **MAX_GROUPS 截断（中，真确性）**：宁缺勿假——被截断（组数 > `MAX_GROUPS`）的决定子**不报任何 FD**（不再输出 truncated 条目）；`_is_non_minimal` 一律用**全量 scanned** 重算真子集，不得复用截断矩阵（`violations_cache` 机制整体移除）。
2. **非有限浮点（中，非法 JSON）**：`_json_value` 把 inf / -inf / nan 转字符串（`"inf"` / `"-inf"` / `"nan"`，选字符串而非 null 以保留证据）；`cmd_profile` 的 `json.dumps` 加 `allow_nan=False` 自检不炸，stdout 恒为严格可解析 JSON。
3. **token 可解析性（低）**：结构化字段（`determinant` / `dependent` / `columns` / `name`）为权威、token 仅作标记；文档明确 token 仅保证 `[A-Za-z0-9_-]` 列名可解析。
4. **被决定列 NULL 语义（低）**：语义保留（`nunique(dropna=False)`：组内 NULL 与非 NULL 混合计为违例、组内全 NULL 不违例），补锚定用例防回归。
5. **全 NULL 列（低）**：`dtype=empty` 时 `inferred_type` 输出 **null**（二选一取 null 而非 "unknown"），文档化。
6. **float 精度噪声（低）**：**仅 decimal 列输出 `precision_scale`**，float / integer 置 null（覆盖首次实现裁决「仅数值列」中 float/integer 部分，以本次裁决为准）。
7. **FD 性能（低）**：简单优化——`nunique` 只对被决定候选列算、复用决定子 `ngroup` 结果、被决定列取值数（NULL 计一个值）超组数时基数预剪枝；不追求极致（见下「性能备注」）。
8. **`max_group_ratio` 一名两义（信息）**：fk_fanout 条目字段改名 **`max_group_share`**（= max_group_size / scanned_rows）；构造参数 / CLI `--max-group-ratio`（FD 支持度阈值）名字不动。契约未发布直接改，FRD / observe-data.md / SKILL.md / 测试同步。

### 逐条修复位置

| 评审条目 | 修复 | 位置 |
|---|---|---|
| 1 MAX_GROUPS 截断 × 非最小缓存互污 | 截断决定子不报 FD；`_is_non_minimal` 全量重算（带基数预剪枝） | `profiler.py` `_functional_dependencies` / `_is_non_minimal` |
| 2 非有限浮点非法 JSON | `_json_value` 非有限 float → 字符串；`cmd_profile` `allow_nan=False` | `profiler.py` `_json_value`、`cli/observe.py` `cmd_profile` |
| 3 token 不可解析 | 结构化字段权威 + token 口径文档化 | `docs/specs/observe-data.md`、FRD §4 |
| 4 被决定列 NULL 语义无锚点 | 语义保留 + 锚定用例（混合计违例 / 全 NULL 不违例） | `tests/test_observe_profile.py` |
| 5 全 NULL 列误报 text | `dtype=empty` → `inferred_type: null` | `profiler.py` `_infer_sql_type` |
| 6 float 精度噪声 | 仅 decimal 输出 `precision_scale` | `profiler.py` `_column_evidence` |
| 7 违例矩阵 O(列数²) groupby | nunique 只算 dependents + 支持度/基数预剪枝 + 复用 ngroup | `profiler.py` `_functional_dependencies` / `_violations_map` |
| 8 `max_group_ratio` 一名两义 | 条目字段改名 `max_group_share` | `profiler.py` `_fk_fanout` + 文档 + 测试 |

### 缺测补齐（评审 8 项）

`tests/test_observe_profile.py`（40 → 51 用例）：

1. MAX_GROUPS 截断 × 非最小决定子剔除交互（评审实测场景：MAX_GROUPS=2、a 组内 c 恒定/违例混布、(a,b)->c）——`test_fd_max_groups_truncation_non_minimal_interaction`（另 `test_fd_max_groups_truncated_det_not_reported` 替换原截断标注用例）；
2. 被决定列含 NULL 的 FD 语义——`test_fd_dependent_null_mixed_in_group_is_violation` / `test_fd_dependent_all_null_group_not_violation`；
3. 非有限浮点 strict JSON 往返——`test_enum_values_non_finite_floats_strict_json` / `test_json_value_non_finite_float_to_string`；
4. `_precision_scale` 跳过分支（Decimal NaN/Infinity）——`test_precision_scale_skips_non_finite_decimal`；
5. 全 NULL 列 `dtype=empty` / `inferred_type: null`——`test_all_null_column_inferred_type_null`；
6. 非 `[A-Za-z0-9_-]` 列名 token 与 `columns[].name` 契约——`test_non_standard_column_names_structured_fields_authoritative`；
7. bytes 列（infer_dtype "bytes"→"string"）长度与 enum_values 行为——`test_bytes_column_mapped_to_string`；
8. CLI 多表路径（`--dataframes` 多个 / 省略全表）与 `--max-group-ratio` 合法值端到端——`test_cmd_profile_multiple_dataframes_and_selection` / `test_cmd_profile_max_group_ratio_valid_values`。

### 性能备注（评审第 7 条）

FD 违例矩阵仍为最坏 O(列数²) 级 groupby（50 列上限内），本轮只做低成本剪枝：`nunique` 从全列缩到被决定候选列、决定子 `ngroup` 结果复用（`_violations_map` 不再重复算分组）、被决定列取值数（NULL 计一个值）超组数直接判必有违例跳过。实测默认扫描 ≤ 1000 行、50 列最坏场景仍在秒级；如需进一步优化可做子集分组缓存 / 进度提示，本期不做。

### 修复后验证记录

- `uv run python -m pytest tests/` → **801 passed, 21 skipped**（原 790 + 11 净新增用例）
- `uv run ruff check .` → All checks passed!
- `uv run ruff format --check .` → 134 files already formatted
- explorer.py 仍零触碰；pyproject 版本号与依赖未动；uv.lock 未入提交。
