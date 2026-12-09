# A3 FRD：graphmodel.py 单一 schema 源（元模型）

> 归属：`docs/task-plan.json` round8 A3。依据
> [round8 实施简报](../../plans/2026-12-07-round8-implementation-brief.md) §A3 + 决策 D4（最终版）。
> 迁移基准：[data-model.md](../../specs/data-model.md)（现行 6 节点 9 边 / CSV 格式 / ID 格式的真源）。

## 1. 背景与目标

现状：6 节点 9 边的 schema 事实散在多处——data-model.md 文本、`node_id.NODE_PREFIXES`、
`write_node_csv` 的表头拼接、`import_report` 的 `NODE_CSVS`/`EDGE_CSVS` 与校验规则、
falkordb_loader / ladybug_loader 各自的表头容错逻辑。改一处属性要同步 N 处。

目标：元模型单点声明 `src/govio/graphmodel.py`（根级共享模块，A1 import-linter 允许的落位，
metadata / graph / cli 各包从根级 import，不新增包间边），声明内容 = **6 节点 9 边的
类型/属性/属性类型/业务键 + CSV 表头格式 + 必填校验 + 增量分类键**（A.3 表，与 A5 共用）。
由此生成/驱动简报 §A3 的 4 项：

1. **CSV 序列化/反序列化**：`parse_node_csv` / `parse_edge_csv` 一个解析器收编
   falkordb_loader / ladybug_loader 的表头容错；
2. **导入校验规则**：`import_report.run_validation_checks` 的 duplicate/missing/orphan
   由元模型数据驱动（文件→类型映射、ID 列格式、必填属性）；
3. **`write_node_csv` / `node_id.NODE_PREFIXES`**：表头与前缀从元模型取（`node_id`
   生成逻辑本身不动）；
4. **data-model.md 生成**（D4）：`docs/specs/data-model.md` 由生成器产出（生成物入仓），
   CI 加 `--check` 防漂移门禁（diff 即红）。

## 2. 元模型声明形状（契约）

```python
@dataclass(frozen=True)
class Attr:        # 属性：name / type（"string" | "int" | "json"）/ description
@dataclass(frozen=True)
class NodeSpec:    # node_type / prefix / business_key / attrs / required / diff_key
@dataclass(frozen=True)
class EdgeSpec:    # edge_type / source / target / attrs / diff_key
```

- **NODE_SPECS / EDGE_SPECS** 为唯一定义点，顺序即 data-model.md 表格顺序。
- **required**（必填校验）：ID 列恒检非空；`required` 中的属性在 CSV 列存在时检非空
  （缺列不报，容忍历史裁剪 CSV——与现行「name 有列时必填」口径同构）。
  节点 required = 业务键 +（有 name 属性的类型加）`name`；边必填 = 端点 ID 非空。
- **diff_key**（增量分类键，A.3 表，仅声明，A5 在仓储/ChangeSet 层消费；本轮 merge
  分类行为不动）：
  - Wave1 节点：Datasource `datasource_name` / PhysicalTable `full_table_name` / Col `column`（快照 diff）
  - Standard `standard_id`（属性 diff，容忍 pivot 动态列漂移）
  - Metric `code` + `version` + `effective_from`；Dimension `code`（A.3 未列，回退业务键）
  - 边：`source`/`target` = 端点业务键占位符。COMPLIES_WITH `(source, target)` ≡
    A.3 的 `(column, standard_id)`；RELATES_TO `(source, target, relationship_type)` ≡
    A.3 原词；其余边（含 Wave1 的 HAS_COLUMN/OWNS 与指标系 5 边）= `(source, target)`，
    与现行 merge 去重列（端点对）同构。
- **CSV 表头格式**：`node_id_header(type)` = `:ID(NodeType)`；边端点 `:START_ID(Src)` /
  `:END_ID(Dst)`（由 EdgeSpec.source/target 推出）；文件名 `{NodeType}.csv` / `{EDGE}.csv`。
  属性列名与列序来自 DataFrame（Standard 有 pivot 动态列，属性集开放）。

## 3. 解析器契约（表头容错收编）

`parse_node_csv(path) -> ParsedNodeCsv{node_type, id_col, prop_cols, df}`、
`parse_edge_csv(path) -> ParsedEdgeCsv{source_type, target_type, start_col, end_col, prop_cols, df}`：

- 按列名识别 `:ID(...)` / `:START_ID(...)` / `:END_ID(...)`，**不强制列位置**（不在首列
  时重排兜底），从表头提取节点/边端点类型；
- 边表全空杂散列（如历史 `source,target`）丢弃并 stderr 告警（文案随 ladybug 现状）；
- 表头无可识别 ID 列时抛可读 `ValueError`（文案随 ladybug 现状）；
- 读取口径 `pd.read_csv(dtype=str).fillna("")`。

**收编后的行为差异（有意统一，非 breaking）**：falkordb 增量 upsert 此前对「端点列不在
首列」的边 CSV 静默跳过、对节点 CSV 不校验 ID 列，收编后与 ladybug 同口径——容错输入
重排后正常装载；完全无 ID 列的文件跳过（保持不崩溃）。标准产物（表头规范）行为逐字节不变。

## 4. 生成器契约

- `python -m govio.graphmodel`：重新生成 `docs/specs/data-model.md`（默认路径按
  仓库根解析，可传参覆盖）；
- `python -m govio.graphmodel --check`：渲染结果与入仓文件比对（换行读取时归一），
  一致 exit 0；漂移时打印 unified diff、exit 1；
- 生成物内容 = 迁移基准逐字节一致（schema 内容不动，仅来源改为生成）；
- CI（`.github/workflows/ci.yml` lint job）加一行防漂移门禁。

## 5. 验收与验证路径

1. **元模型为唯一定义点**：新增一个属性只改 graphmodel.py 一处即全链路生效。验证路径
   （tests/test_graphmodel.py::test_new_attr_propagates_from_single_declaration）：
   向 Col 的 NodeSpec 注入新属性声明后——(a) `render_data_model()` 的 Key Attributes
   出现该属性；(b) 声明进 required 后 `run_validation_checks` 对空值报 missing_required；
   (c) 声明为 int 后进入数值属性集（loader INT64 / CSV 整数文本口径）；(d) 解析器/序列化
   自动容纳该列（属性列开放）。
2. **CSV 产物逐字节一致**：golden 锁定（tests/golden/graphmodel/，迁移前基线入仓），
   含 step 管线全 6 节点 9 边 + `make_csv` 老路径；表头容错输入的解析等价性单独锁定。
   行终止符说明：`to_csv` 用 `os.linesep`（Windows CRLF / Linux LF），golden 比较时按
   平台行终止符展开后逐字节比对。
3. **现有 import_report 用例全绿**（断言零改动，可增数据驱动用例）。
4. **四门禁绿**：`uv run --no-sync ruff check .` / `ruff format --check .` / `pytest tests/` /
   `lint-imports`（5 kept 不变，graphmodel 落根级无新包间边）。
5. **--check 反向验证**：临时改动元模型或生成物 → `--check` 红（diff 输出）→ 还原绿。

## 6. 明确不做 / 边界

- AGENTS.md 注释生成（D4 明确不做）；节点/边类型本身的增删（只做声明单点化，不动
  schema 内容）；`node_id` 生成逻辑（make_id / assign_node_ids）不动；merge 分类键
  语义不动（A.3 diff_key 仅声明，A5 消费）。
- 禁改：docs/task-plan.json、docs/roadmap.md、docs/specs/README.md（需要的改动写进
  progress.md「待整合者同步」）。
