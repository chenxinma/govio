# A3 graphmodel.py 单一 schema 源（元模型）—— progress

## 目标

元模型单点声明（`src/govio/graphmodel.py`）= 6 节点 9 边的类型/属性/属性类型/业务键
+ CSV 表头格式 + 必填校验 + 增量分类键（A.3 表，与 A5 共用），由此生成/驱动
CSV 序列化/反序列化、导入校验规则、`write_node_csv`/`NODE_PREFIXES`、
data-model.md 生成（D4：生成物入仓 + CI --check 防漂移）。FRD/design 见本目录。

## 提交序列

| 提交 | 内容 |
|---|---|
| `570d1f5` | graphmodel 元模型 + CSV 解析器 + golden 基线（迁移前捕获）+ FRD/design |
| `c3998be` | loader 表头容错收编 + write_node_csv/node_id 前缀接入元模型 |
| `45d5ebe` | import_report 校验规则数据驱动 + 单点传播测试 |
| `54be674` | CI data-model 防漂移门禁（D4） |
| （本提交） | docs 同步 + progress/status |

## 改动文件

- `src/govio/graphmodel.py`（新建）：元模型声明（NODE_SPECS/EDGE_SPECS + Attr/NodeSpec/
  EdgeSpec）、派生查询（node_prefixes/node_csv_files/edge_csv_files/integer_attr_names/
  required_attrs/node_id_header/edge_start_header/edge_end_header）、CSV 解析器
  （parse_node_csv/parse_edge_csv，表头容错单点）、data-model.md 生成器
  （render_data_model + main，`python -m govio.graphmodel [--check]`）
- `src/govio/metadata/node_id.py`：NODE_PREFIXES 从元模型派生；write_node_csv 表头
  从元模型取（make_id/assign_node_ids 生成逻辑未动）
- `src/govio/cli/meta/merge.py`：`:ID(...)` 表头识别同源（node_id_header）
- `src/govio/graph/ladybug_loader.py`：`_node_spec`/`_edge_spec` 表头容错收编到解析器
  （仅留 id/from/to 改名 + int 转数值）；`_NUMERIC_COLS`/`_NODE_CSVS`/`_EDGE_CSVS` 派生
- `src/govio/graph/falkordb_loader.py`：upsert 两循环改用解析器（查询拼装/列序不动，
  标准产物打印查询逐字节不变）；文件映射派生；pandas 读取收编后移除未用 import
- `src/govio/metadata/import_report.py`：NODE_CSVS/EDGE_CSVS 常量与表头探测试函数退役，
  改调用时取元模型；missing_required 必填集由 required_attrs 驱动；duplicate/orphan
  逻辑、消息格式、check 名称/顺序不动
- `tests/test_graphmodel.py`（新增）：声明形状/A.3 diff_key/表头格式锁定、解析器容错
  与解析等价性、生成器 --check 绿/红、单点传播（新增属性 → 文档/必填/数值/序列化）
- `tests/test_graphmodel_golden.py` + `tests/golden/graphmodel/`（新增）：CSV 产物
  golden（step 管线全 6 节点 8 类边 + make_csv 老路径 + SUPERSEDES 序列化层）
- `.github/workflows/ci.yml`：lint job 加 `python -m govio.graphmodel --check` 一行
- `docs/specs/metadata.md`：校验口径（必填集数据驱动）+ 前缀/表头派生说明
- `docs/specs/data-model.md`：**内容零变更**（生成器渲染与迁移基准逐字节一致，
  provenance 由生成器/CI/本文档承载）

## 验证命令与结果（四门禁全绿）

```
uv run --no-sync ruff check .            → All checks passed!
uv run --no-sync ruff format --check .   → 127 files already formatted
uv run --no-sync pytest tests/           → 682 passed, 18 skipped
uv run --no-sync lint-imports            → Contracts: 5 kept, 0 broken
uv run --no-sync python -m govio.graphmodel --check → data-model 无漂移（exit 0）
```

## golden 一致性验证（验收 2）

- golden 基线在**迁移前**捕获（`570d1f5`，管线尚未接元模型），迁移后
  （`c3998be`/`45d5ebe`）同套测试全绿 → 迁移前后 CSV 产物一致。
- 覆盖：step 管线 14 个 CSV（6 节点 + HAS_COLUMN/OWNS/COMPLIES_WITH/RELATES_TO/
  USES_TABLE/REFERS_COLUMN/DERIVED_FROM/DIMENSION_USED）+ make_csv 老路径 13 个 +
  SUPERSEDES 序列化层 1 个 = 全 6 节点 9 边。
- 表头容错输入的解析等价性：ID 列不在首列 / 边端点列不在首列 + 全空杂散列
  （source,target 历史杂散列）→ 解析结果与规范输入逐格相等（tests/test_graphmodel.py）。
- 行终止符口径：`to_csv` 用 `os.linesep`（Windows CRLF / Linux LF），golden 存 LF、
  比对时归一后逐字节比较；本次迁移前后对比在同一 Windows 平台为纯逐字节一致。

## --check 反向验证（验收 5）

```
$ printf '\n手工漂移测试\n' >> docs/specs/data-model.md
$ python -m govio.graphmodel --check
--- .../docs/specs/data-model.md
+++ graphmodel.render_data_model()
@@ -148,5 +148,3 @@ ...（diff 输出）
data-model 漂移: ...（请运行 python -m govio.graphmodel 重新生成）
EXIT=1
$ cp 备份还原后重跑
data-model 无漂移: ...
EXIT=0
```

## 单点传播验证（验收 1）

`tests/test_graphmodel.py::test_new_attr_propagates_from_single_declaration`：
monkeypatch 向 Col 注入新属性声明（含 int 类型）→ (a) render_data_model 的 Key
Attributes 出现；(b) 进 required 后 run_validation_checks 报「comment 为空」；
(c) integer_attr_names() 含新 int 属性（loader INT64 口径）；(d) 序列化/解析对新列
开放（test_serde_passes_through_new_attr_columns）。节点/边**类型**增删明确不做，
不在验证路径内。

## 遗留问题 / 残余风险

- falkordb 增量 upsert 的容错口径与 ladybug 统一（FRD §3 已声明）：端点列不在首列的
  边 CSV 从「静默跳过」变为「重排后装载」；无可识别 ID 列的文件保持静默跳过
  （不崩溃、stdout/stderr 零变化）。标准产物行为逐字节不变。
- import_report 对「表头不合约定」的文件跳过口径不变，但识别规则统一为解析器口径
  （`:ID(...)` 须带右括号、位置不限）；极端非规范表头的行为差异见 FRD §3。
- A.3 diff_key 仅在元模型声明（NodeSpec/EdgeSpec.diff_key），本轮 merge/classify
  调用未改键（保 CSV 产物与 changes 口径不变），A5 在仓储/ChangeSet 层消费。

## 待整合者同步

1. `docs/task-plan.json` / `docs/roadmap.md` / `docs/specs/README.md`（禁改）：
   A3 完成状态与 graphmodel 模块介绍。
2. `AGENTS.md` 文件树（未授权）：可补根级 `graphmodel.py`（与 `exprnorm.py` /
   `metric_rules.py` 先例同级）。
3. 存量怪例（非本次引入，未改）：`falkordb_loader.import_csv_to_falkordb`（bulk
   全量）的关系清单历来不含 `COMPLIES_WITH`，即 bulk 路径不导入贯标边；请判断
   是否为存量缺陷并另行立项。
4. `docs/specs/graph.md`（未授权）：loader 表头容错描述仍准确（行为未变），但该节
   「兕底」错别字（应为「兜底」）可顺手修正；`ladybug_loader` 同名错别字本次已随
   docstring 重写修正。
5. `docs/specs/data-model.md` 为生成物但未加「勿手改」标记（为保迁移基准逐字节
   一致）；如需标记请走生成器模板统一加，勿手改文件。
