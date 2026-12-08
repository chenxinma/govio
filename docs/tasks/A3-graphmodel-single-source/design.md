# A3 design：graphmodel.py 单一 schema 源

FRD 见 [FRD.md](FRD.md)。本文记录实现结构与接线点。

## 1. 模块落位与依赖

`src/govio/graphmodel.py`（根级，先例 `govio/exprnorm.py` / `govio/metric_rules.py`）。
只依赖 stdlib + pandas，**不 import govio 其它包**（各包从根级 import 它，无包间新边，
import-linter 5 contracts 不变）。惰性导入护栏（test_lazy_imports）不受影响：
`govio.cli` 快速路径不触达本模块。

## 2. 声明形状

```python
@dataclass(frozen=True)
class Attr:      # name, type("string"|"int"|"json"), description
@dataclass(frozen=True)
class NodeSpec:  # node_type, prefix, business_key, attrs, required, diff_key, dynamic_attrs, id_example
@dataclass(frozen=True)
class EdgeSpec:  # edge_type, source, target, attrs, diff_key
```

- `NODE_SPECS` / `EDGE_SPECS`：元组，顺序 = data-model.md 表格顺序（6 节点 / 9 边）。
- 属性集 = data-model.md「Key Attributes」声明列（迁移基准，Col 的运行时附加列
  `data_entity_type` 等不在声明内，序列化/解析按开放属性列放行）。
- `dynamic_attrs=True`（Standard）：pivot 动态属性列，声明列只有 `standard_id`/`name`。
- `diff_key`：FRD §2 的 A.3 表（仅声明；本轮 merge/classify 调用不动）。

派生 helper（全部按调用时查表，monkeypatch NODE_SPECS 即全局生效）：
`node_prefixes()` / `node_csv_files()` / `edge_csv_files()` / `integer_attr_names()`
（int 属性名并集 = {size, precision, scale, order_no}，即 ladybug 现 `_NUMERIC_COLS`）/
`node_id_header()` / `edge_start_header()` / `edge_end_header()` / `required_attrs()`。

## 3. CSV 解析器（表头容错单点）

```python
@dataclass(frozen=True)
class ParsedNodeCsv:  # node_type, id_col, prop_cols, df（列序 [id_col, *prop_cols]，原列名）
@dataclass(frozen=True)
class ParsedEdgeCsv:  # source_type, target_type, start_col, end_col, prop_cols, df
```

- `parse_node_csv` / `parse_edge_csv`：按列名识别 ID/端点列（位置不强制，重排兜底），
  从表头提取类型名；边表全空杂散列丢弃 + stderr 告警；无可识别 ID 列抛可读 ValueError。
  错误/告警文案逐字沿用 ladybug `_node_spec` / `_edge_spec` 现状。
- 读取 `pd.read_csv(dtype=str).fillna("")`（与两个 loader 现状一致）。

**接线**：
- `graph/ladybug_loader.py`：`_node_spec`/`_edge_spec` 瘦身为「解析器 + 改名 id/from/to +
  int 列转数值（`integer_attr_names()`）」；`_NODE_CSVS`/`_EDGE_CSVS` 从元模型取。
- `graph/falkordb_loader.py`：upsert 两个循环改用解析器（查询拼装不动——节点全列序
  MERGE、边 `cols[2:]` 属性序，标准产物的打印查询逐字节不变）；无 ID 列的文件跳过
  （保持不崩溃，注释注明 FRD §3 的统一容错差异）；文件映射从元模型取。

## 4. 校验数据驱动（import_report）

- `NODE_CSVS`/`EDGE_CSVS` 模块常量退役，`collect_import_counts` / `run_validation_checks`
  调用时取 `graphmodel.node_csv_files()` / `edge_csv_files()`；
- header 探测（`_node_id_col`/`_edge_id_cols`）退役 → 解析器（ValueError → 跳过该文件，
  维持「表头不合约定的文件不计数不校验」现状）；
- `missing_required` 的必填属性来自 `NodeSpec.required`（ID 列恒检 + 必填属性**列存在时**
  检非空）；duplicate/orphan 逻辑与消息格式不动（现有断言零改动）。

## 5. node_id / merge 接线

- `node_id.NODE_PREFIXES = graphmodel.node_prefixes()`（名字与形状保留）；
  `write_node_csv` 的 `:ID(...)` 表头改 `graphmodel.node_id_header(node_type)`；
  make_id / assign_node_ids 不动。
- `cli/meta/merge.py` 里 `f":ID({node_type})"` 改 `graphmodel.node_id_header(node_type)`
  （读旧 CSV 的表头识别同源）；`pd.read_csv` 读取口径不动（保写出字节）。

## 6. data-model.md 生成器 + CI 防漂移

- `render_data_model() -> str`（LF）：静态散文段 + 元模型渲染的 4 张表
  （Node Types / Node ID / Edge Types / Datasource 属性表）与整数属性列表。
  产物与迁移基准逐字节一致（`--check` 对入仓文件即为证明）。
- `main(argv)`：`python -m govio.graphmodel [path] [--check]`；写模式覆盖生成，
  check 模式 `difflib.unified_diff` 即红（exit 1）。读比较用 `read_text`（换行归一）。
- `.github/workflows/ci.yml` lint job 加一行：
  `uv run --no-sync python -m govio.graphmodel --check`。

## 7. 测试

- `tests/test_graphmodel.py`：声明形状（6 节点 9 边 / 前缀 / 业务键 / A.3 diff_key 锁定）、
  解析器表头容错与解析等价性（容错输入 vs 规范输入）、必填校验数据驱动、
  新增属性单点传播（monkeypatch NODE_SPECS）。
- `tests/test_graphmodel_golden.py`：golden 逐字节锁定（`tests/golden/graphmodel/`）——
  step 管线（mock loader，覆盖 6 节点 9 边全表头）+ `make_csv` 老路径；
  `GOVIO_GOLDEN_REGEN=1` 重新捕获基线；行终止符按平台展开比对（to_csv=os.linesep）。
- `tests/test_import_report.py` 现有用例零改动跑绿；新增数据驱动用例进
  `tests/test_graphmodel.py`。
