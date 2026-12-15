# N2 功能需求文档：observe explore 增强——画像驱动逆向

> 本文件是 govio 仓库（`chenxinma/govio`）改动任务的**功能需求文档（FRD）**，自包含、可直接作为实现任务的输入。
> 来源：GitHub issue [#31](https://github.com/chenxinma/govio/issues/31)；需求源规格（owner 确认可写入本 FRD 自包含）：
> `C:\Users\Administrator\.orca\bots\spec-drafting\deliverables\govio-model\`
> （`2026-12-12-govio-model-spec.md` D8 / §12.5 / R7、`2026-12-12-govio-model-governance-research.md` §3.1）。
> 归属：`docs/task-plan.json` → round9 → N2。

## 1. 背景与目标

govio-model（Node 侧建模工具）逆向流水线用 govio-cli `observe explore` 做证据回填，但现有能力（值重叠率、列名相似度，见 `src/govio/observe_data/core/explorer.py`）不够：

1. **FK 基数无据**：SQL 不表达基数，逆向外键基数只能 `unknown`（govio-model 检查码 RV-001），全靠人工确认；
2. **函数依赖无处自动获得**：3NF 检查（N3-002 部分依赖 / N3-003 传递依赖）拿不到 FD 只能降级 unknown（N3-014）；
3. 候选键、可空性、值域缺数据侧证据（N3-001 实体无声明键等判据落空）。

**目标**：新增画像能力，从**实际数据**推断并输出**证据**（不是结论），供 govio-model 逆向流水线回填 `evidence`/`confidence` 字段。

## 2. 纪律约束（govio-model 三态通则，必须遵守）

- **给证据不给结论**：输出只到证据/置信度，基数判定仍是「探查给证据 + 人确认」两步；不输出「这是外键/这是主键」式判定。
- **禁止启发式猜测**：FD 必须精确推断（Shape `--from-data` 语义：无违例组才报告），不做名称相似度类模糊推断。
- **现有能力零回归**：FK 推断（值重叠率、列名相似度）保留，新能力叠加。

## 3. 能力清单与语义（Shape `--from-data` 对照，不引依赖只借语义）

考证依据：`sqllocks-shape` PyPI 包源码 `shape/design/from_data.py`、`shape/profile/dependencies.py`（`design_from_rows` 即 `--from-data` 的实现）。

| 能力 | 输出 | 语义（照 Shape） | 供给 govio-model |
|---|---|---|---|
| 唯一性 | 列/列组（≤`max_key_size`）唯一且非空 → 候选键证据 | 「键 = 取值唯一且永不为空的列组」，精确成立才报 | 候选键推断（N3-001） |
| 精确 FD | `决定子 → 被决定` 及违例组数 | 「无违例组的依赖」才报；决定子须有支持度（见 `max_group_ratio`）；剔除：含 NULL 的决定子、常量列、键的超集、非最小决定子 | 3NF 检查实判（N3-002/003/014） |
| NULL 率 | 每列 `null_count` / `null_rate` | 精确计数 | 佐证 NOT NULL 声明、类型推断 |
| distinct 集合 | `cardinality`（distinct 数）、`cardinality_ratio`、小基数列的 `enum_values`+占比 | 码值/值域证据（数据元素注册表） | 值域证据（DQ-008 类） |
| 类型/长度推断 | 每列推断 `dtype`、字符串长度 min/max、precision/scale | 从值推断（同 Shape `_type`/`string_length`） | 画像驱动逆向完整清单 |
| 量级 | `row_count` | 精确行数（受 §5 行数上限约束） | 非功能需求参考 |

**`max_group_ratio` 语义（owner 决策 7-A，已考证 Shape 源码）**：它**不是输出指标，而是 FD 推断的支持度阈值参数**——决定子必须重复出现（distinct 值数 / 行数 ≤ `max_group_ratio`，默认 **0.5**），否则近唯一列会伪造成「决定一切」的 FD。实现照此语义（模块常量 `MAX_GROUP_RATIO = 0.5`，可留 CLI 旗标但默认值不变）。
原 issue 表中「分组基数比 → 关系基数/连接扇出证据」的理解与 Shape 原义不符，**扇出证据另立指标**：`max_group_size`（按 FK 候选列分组的最大组行数）与 `distinct_group_count`、`max_group_share`（= max_group_size / scanned_rows；条目字段，与支持度阈值参数 `max_group_ratio` 不同名不同义），供 FK 基数（1:1 / 1:N / M:N 倾向）从 unknown 变有据。

FD 推断规模上限（照 Shape，模块常量）：`MAX_KEY_SIZE = 2`、`MAX_DETERMINANT = 2`、`MAX_COLUMNS_FOR_PAIRS = 50`（超出列数不出组合证据并标注）、`MAX_GROUPS = 100_000`（决定子分组数上限，超出该决定子**不报任何 FD**——宁缺勿假，PR #33 评审修复口径：截断子集上的 0 违例不能作全量证据，非最小决定子判定按全量扫描重算真子集）。

## 4. 输出契约（owner 决策 8-A：新增 `observe profile` 子命令）

现有 `observe explore`（表间关系 JSON）**不动**，新增独立子命令：

```
govio-cli observe profile [--dataframes df1 df2 ...] [--max-group-ratio 0.5]
```

- 不给 `--dataframes` 时对 ObserveStore 全部 DataFrame 画像（与 `explore` 现状一致）。
- stdout 输出 JSON（与 `observe load`/`explore` 的 `{"success": true, ...}` 契约一致）；失败走 `❌` stderr + 非 0 退出码（沿 I1/J2 退出码契约）。

输出结构（每表一段，列证据为数组）：

```json
{
  "success": true,
  "tables": {
    "<df_name>": {
      "row_count": 40, "scanned_rows": 40, "truncated": false,
      "columns": [
        {
          "name": "id", "dtype": "integer", "inferred_type": "integer",
          "nullable": false, "null_count": 0, "null_rate": 0.0,
          "cardinality": 40, "cardinality_ratio": 1.0,
          "string_length": {"min": 3, "max": 3},
          "enum_values": null,
          "evidence": ["explore:null_rate=0.0", "explore:cardinality=40"],
          "confidence": 1.0
        }
      ],
      "candidate_keys": [
        {"columns": ["id"], "evidence": "explore:unique", "confidence": 1.0, "truncated": false}
      ],
      "functional_dependencies": [
        {"determinant": ["zip"], "dependent": "city", "violating_groups": 0,
         "determinant_groups": 3, "evidence": "explore:fd=zip->city", "confidence": 1.0, "truncated": false}
      ],
      "fk_fanout": [
        {"column": "order_id", "distinct_group_count": 12, "max_group_size": 3, "max_group_share": 0.37,
         "evidence": "explore:fanout=order_id", "confidence": 1.0, "truncated": false}
      ]
    }
  }
}
```

**evidence/confidence token 格式（owner 决策 10，对齐 govio-model spec metadata 键）**：token 形如 `explore:<kind>=<value>`（`explore:unique`、`explore:fd=zip->city`、`explore:null_rate=0.0`、`explore:fanout=order_id`），`confidence` 0–1：**全量精确成立 = 1.0**；受 §5 行数上限截断（样本）时 `truncated: true` 且 `confidence = 0.5`（样本证据 ≠ 精确，约定值）。既有 `explore` FK 证据 token `explore:overlap=0.83` 风格保持不变。token 仅保证 `[A-Za-z0-9_-]` 列名可解析，结构化字段（`determinant` / `dependent` / `columns` / `name`）为权威（PR #33 评审修复口径）。

契约细节（PR #33 评审修复口径）：`precision_scale` 仅 decimal 列输出（float / integer 置 null，避免 `str(float)` 展开噪声）；全 NULL / 无值列（`dtype=empty`）`inferred_type` 为 null（不误导为 text）；`enum_values` 中非有限浮点以字符串 `"inf"` / `"-inf"` / `"nan"` 输出，保证严格可解析 JSON。

## 5. 性能上限（owner 决策 9：sql_guard 思路，环境变量配置，默认 1000）

- 画像扫描行数上限：环境变量 **`GOVIO_OBSERVE_PROFILE_MAX_ROWS`**，默认 **1000**（非法值回落默认并告警）。
- 行数 ≤ 上限：全量精确画像（`truncated: false`）。
- 行数 > 上限：只扫描前 N 行（受控 LIMIT 读取），置 `truncated: true`、`confidence: 0.5`，并在 `scanned_rows`/`row_count` 中如实标注；此时 FD/唯一性为**样本证据**，全量精确判定需显式调高上限。
- 所有画像查询走只读通道并经 `sql_guard` 白名单口径（只 SELECT，永不写源库），与既有并发契约一致。

## 6. 测试要求

- 新增 `tests/test_observe_profile.py`（或按现有命名惯例）：
  - 唯一性：单列/复合列组正反例（含 NULL 破坏唯一）；
  - 精确 FD：有违例组不报、支持度不足（近唯一决定子）不报、含 NULL 决定子/常量列/键超集/非最小决定子不报；
  - NULL 率 / cardinality / enum_values / 类型与长度推断；
  - 扇出证据 `max_group_size` / `distinct_group_count`；
  - 行数上限：默认 1000 截断置 `truncated`/`confidence=0.5`；环境变量改上限生效；
  - 输出 JSON 契约（success/错误分支退出码，沿 I1/J2 契约）。
- 既有 `explore` 用例零回归；全量 `uv run pytest tests/` 绿；门禁三连绿（`ruff check .` / `ruff format --check .` / `pytest tests/`）。

## 7. 文档同步（AGENTS.md 同步规则）

- `docs/specs/observe-data.md`：`observe profile` 子命令、输出结构、evidence token、`GOVIO_OBSERVE_PROFILE_MAX_ROWS`、上限与截断语义。
- `docs/specs/cli.md`：observe 子命令表与退出码契约表补 `profile`（owner 裁决允许的行级补充，见 progress.md 裁决记录）。
- `AGENTS.md` CLI 速查行（`govio-cli observe ...`）补 `observe profile`。
- 相关 skill（`skills/govio-observe/` 若有命令速查）同步。

## 8. 非目标（本期不做）

- 不做启发式/名称相似度 FD；不做「结论式」键/外键判定（给证据不给结论）。
- 增长画像不做增量追踪（增长对比走现有 `observe compare`），本期只出 `row_count` 量级。
- 不改 govio-model（Node 侧消费契约由 govio-model 侧适配）；不改 `observe explore` 现有输出。
- 不引 `sqllocks-shape` 依赖（只对照语义自实现）。

## 9. 验收标准

- [ ] `govio-cli observe profile` 对 ObserveStore DataFrame 输出 §4 结构的 JSON，7 类证据齐全（唯一性、精确 FD、NULL 率、distinct、扇出、类型/长度、量级）
- [ ] FD 精确性可复算验证（违例组数为 0 才报）；支持度阈值按 `max_group_ratio=0.5` 语义生效
- [ ] `explore:...` evidence token + confidence 契合 govio-model spec metadata 键；截断样本证据 `truncated: true` + `confidence: 0.5`
- [ ] `GOVIO_OBSERVE_PROFILE_MAX_ROWS` 默认 1000 可配置，超限截断并如实标注；画像查询只读
- [ ] `observe explore` 既有输出与 FK 推断零回归；失败退出码契约不变
- [ ] §6 测试 + §7 文档同步完成；门禁三连绿

## 10. 交付物

代码改动 + 测试 + §7 文档 + `docs/tasks/N2-explore-profiling/progress.md` 与 `status.json`（过程记录与完成状态，实现方写入）。
