# govio.graph -- Graph Backends

Provides three graph backend implementations with a unified `schema` property and `query()` method.

## NetworkXGraph

`networkx_graph.py`

Loads a GML file into an in-memory NetworkX directed graph.

### Constructor

```python
NetworkXGraph(graph: str | PathLike = "ontology.gml")
```

- Raises `FileNotFoundError` if file missing
- Calls `refresh_schema()` on init

### Properties

| Property | Type | Description |
|---|---|---|
| `schema` | `str` | Human-readable schema: node types, edge types, edge relationships |
| `G` | `nx.Graph` | Underlying NetworkX graph object |

### Methods

```python
refresh_schema() -> None
```

Scans all nodes/edges to build schema dict:
- `node_types`: `type -> attribute keys`
- `edge_relationships`: `(src_type)-[rel_type]->(dst_type) -> attribute keys`

Nodes must have `node_type` attribute. Edges use `edge_type` (defaults to `"connected_to"`).

---

## FalkorDBGraph

`falkordb_graph.py`

Connects to a FalkorDB (Redis-based) graph database.

### Constructor

```python
FalkorDBGraph(graph: str = "ontology", host: str = 'localhost', port: int = 6379)
```

- Connects via `FalkorDB(host=host, port=port)`
- Selects graph by name
- Calls `refresh_schema()` on init

### Properties

| Property | Type | Description |
|---|---|---|
| `schema` | `str` | Formatted schema: node labels, properties, relationship patterns, relationship properties |

### Methods

```python
refresh_schema() -> None
query(query: str, params: dict | None = None) -> list[list[Any]]
query_with_columns(query: str, params: dict | None = None) -> tuple[list[str], list[list[Any]]]
```

`query` executes a read-only Cypher query via `self._g.ro_query()`. Raises `ValueError` on invalid Cypher.
`query_with_columns` additionally returns column names from `result.header`（`[[name, type], ...]`，即 RETURN 别名）；`query()` 等价于取其第二项。

### Private Methods

| Method | Returns | Description |
|---|---|---|
| `_get_labels()` | `Generator[str]` | Yields all node labels via `CALL db.labels()` |
| `_get_property_names(node)` | `Generator[str]` | Yields distinct property keys for a label |
| `_get_relateships()` | `Generator[dict]` | Yields `{start, type, end}` for all relationship patterns |
| `_get_rel_properties()` | `Generator[dict]` | Yields `{types, keys}` for relationship properties |
| `_wrap_name(name)` | `str` | Wraps reserved names in backticks |

---

## LadybugGraph

`ladybug_graph.py`

Embedded local graph database backed by `.lbdb` files. Uses the `ladybug` Python library. Interface aligned with FalkorDBGraph.

### Constructor

```python
LadybugGraph(
    db_path: str | PathLike = "ontology.lbdb",
    *,
    buffer_pool_size: int = 256 * 1024 * 1024,  # 256MB
    max_db_size: int = 1 * 1024 * 1024 * 1024,   # 1GB
    read_only: bool = False,
)
```

- Creates `lb.Database` and `lb.Connection`
- Calls `refresh_schema()` on init
- `max_db_size` must be explicitly set (default 8TB mmap fails on most environments)

### Properties

| Property | Type | Description |
|---|---|---|
| `schema` | `str` | Formatted schema string with nodes, relations, and relationship patterns |
| `conn` | `lb.Connection` | Raw Ladybug connection for advanced usage |

### Methods

```python
refresh_schema() -> None
query(query: str, params: dict | None = None) -> list[list[Any]]
query_with_columns(query: str, params: dict | None = None) -> tuple[list[str], list[list[Any]]]
```

`query` executes Cypher and returns `list[list]` (data rows without headers). Raises `ValueError` on invalid Cypher.
`query_with_columns` additionally returns column names via `get_column_names()`（RETURN 别名）；`query()` 等价于取其第二项。

### Private Methods

| Method | Description |
|---|---|
| `_show_tables()` | Returns `[{name, type}]` via `CALL SHOW_TABLES()` |
| `_node_properties(label)` | Returns `(property_names, pk_name)` via `CALL TABLE_INFO()` |
| `_rel_endpoints(rel)` | Discovers `(src_label, dst_label)` for a relationship type |
| `_bt(name)` | Wraps identifier in backticks |
| `_bt_val(value)` | Escapes string literal for Cypher |

### Notes

- Ladybug uses **backticks** for identifiers (double quotes cause parse errors)
- `query()` returns `list[list]` (not `list[dict]`), consistent with FalkorDB's `ro_query` result format；`query_with_columns()` 额外返回 RETURN 别名列表（CLI 输出 records 的字段名来源）
- Ladybug Cypher 方言限制（详见 `skills/govio-query/reference-ladybug.md` 的"Cypher 方言坑"）：
  - Col 的 `column` 属性是保留字，必须反引号 `` c.`column` ``；且其值为全限定名，按列名过滤用 `column_name`
  - `WITH ... ORDER BY` 必须跟 `SKIP`/`LIMIT`
  - 不支持窗口函数（`OVER ()` 解析报错），用 `collect`/`size` 或分两段查询
  - `round(x, n)` 必须带小数位参数；无 `toFloat()`，浮点除法用 `x * 1.0 / y`
  - 变量/别名不能用保留字（如 `all`、`order`）
  - 聚合后仅分组键/聚合结果在作用域，不能再引用原变量

### 并发契约（Ladybug）

引擎硬约束（docs.ladybugdb.com/concurrency）：同一库文件**要么 1 个
READ_WRITE、要么 N 个 READ_ONLY Database 对象，二者不可共存**（跨进程同理）。
Govio 约定：

- 读路径（query / recommend / assets / 知识支持 Cypher）一律 `read_only=True`
  打开（`GraphFactory.create` 默认只读）；唯一写者是 `meta graph`；
- 写入采用 copy-on-write：新代文件（`<db>.gen<N>`）上写入，成功后原子切换
  `CURRENT` 指针（见下文 ladybug_generation）；读者任意时刻见完整旧版或新版；
- 写者串行化：`<db>.lock` advisory 锁（`govio.locks.FileLock`，Windows
  `msvcrt.locking` / POSIX `fcntl.flock`，进程死亡自动释放）；
- 锁冲突转译为 `GovioLockError`（退出码 5，可重试）/ `GovioLockFatal`（退出码 6），
  不透出引擎裸异常；只读打开不存在的库报 `FileNotFoundError`（只读模式不建库）。

### Ladybug Generation（copy-on-write 代际指针）

`ladybug_generation.py`

```python
resolve_db_path(db_path) -> Path            # 解析 CURRENT 指针 → 当前代；无指针返回原路径
next_gen_path(db_path) -> Path              # 分配 <db>.gen<N>（N 递增）
materialize_new_gen(db_path, *, copy_current) -> Path  # 生成新代（增量模式复制当前代含 .wal）
switch_generation(db_path, gen) -> None     # 原子切换 CURRENT（tempfile + os.replace）
gc_generations(db_path) -> None             # 保留当前 + 上一代，清理更早代与直连旧库
delete_generations(db_path) -> None         # 清空全部代际与指针（meta graph delete）
```

布局：`ontology.lbdb`（直连旧部署）、`ontology.lbdb.gen<N>`（代际库）、
`ontology.lbdb.CURRENT`（文本指针）。指针切换与读取均带退避重试
（`govio.fsutil.atomic_replace` / `read_text_with_retry`，Windows 下替换瞬间
读者句柄竞争会抛 PermissionError）；规避 Windows 下 `os.replace` 无法替换
被打开大文件的限制；旧代删除失败（被读者打开）留待下次 GC。

---

## CSV Loaders

Node/edge 文件清单与命名约定见 [data-model.md](data-model.md#csv-conventions)（节点：`Datasource`、`PhysicalTable`、`Col`、`Standard`、`Metric`、`Dimension`）。

### FalkorDB Bulk Loader

`falkordb_loader.py`

```python
import_csv_to_falkordb(csv_dir, host, port, graph_name) -> None  # Full rebuild (DELETE + INSERT)
upsert_csv_to_falkordb(csv_dir, host, port, graph_name) -> None   # Incremental MERGE
```

### Ladybug Loader

`ladybug_loader.py`

```python
import_csv_to_ladybug(csv_dir, db_path, buffer_pool_size, max_db_size) -> None  # Full rebuild
upsert_csv_to_ladybug(csv_dir, db_path, buffer_pool_size, max_db_size) -> None   # Incremental MERGE
```

属性类型：默认列为 STRING，数值型属性列 `size`/`precision`/`scale`/`order_no` 建为 INT64
（读 CSV 时 `pd.to_numeric` 转换，缺失值兑底 0），保证 `ORDER BY order_no` 等为数值语义。
存量 STRING 列的旧 `.lbdb` 需全量重建才能获得 INT64 列。

`meta graph` 调用时 loader 的 `db_path` 传入的是**新代文件**（ladybug_generation
的 copy-on-write 流程），加载本身与代际切换解耦，loader 可对任意路径独立使用。

表头容错与旧库兼容：

- 边表按**列名**识别 `:START_ID(...)` / `:END_ID(...)`，不强制列位置（不在最前时自动重排兕底）；
  全空杂散列（如历史产物 `source,target`）丢弃并告警后导入；节点表同理按 `:ID(...)` 列名识别
- 端点列缺失时抛可读 `ValueError`（「边表表头不符合规范：应以 :START_ID(...)、:END_ID(...) 开头」），
  不透出 Ladybug Binder 裸异常
- `upsert_csv_to_ladybug` 写入前按 `TABLE_INFO` 读目标表 schema：旧版表结构缺少属性列
  （如 `node_id`）时跳过缺失列的 SET 并告警，指引用 `meta graph --mode rebuild` 全量重建
  （Ladybug 不支持 `ALTER TABLE` 就地加列，无法自动迁移）；不会再报
  `Cannot find property ... for n` 裸异常。全量重建（`import_csv_to_ladybug`）先 DROP 全部表，
  无 schema 漂移问题

---

### NetworkX Loader (CSV → GML)

`networkx_loader.py`（原 `metadata/gen_networkx.py`，Phase 3 归位到 `graph/`）

```python
load_nodes(csv_dir: str) -> list[dict]
load_edges(csv_dir: str) -> pd.DataFrame
build_graph(csv_dir: str, output_gml: str, incremental: bool = False)
gml_generate() -> None  # CLI: --csv, -o/--output
```

读 CSV 节点/边构建 `nx.DiGraph` 并写出 GML（`ontology.gml`），是 NetworkX 后端的数据装载入口，
由 `govio-cli meta graph`（`_update_graph`）与 `meta import-schema` 调用。

- 节点 CSV 首列 `:ID({node_name})` 标明节点类型，`name` 列作展示名；边 CSV 首两列 `:START_ID(...)` / `:END_ID(...)`
- 支持节点：Datasource、PhysicalTable、Col、Standard、Metric、Dimension
- 支持边：HAS_COLUMN、OWNS、COMPLIES_WITH、RELATES_TO、USES_TABLE、REFERS_COLUMN、DERIVED_FROM、DIMENSION_USED、SUPERSEDES
- `incremental=True` 先 `nx.read_gml` 读旧图再合并新数据，否则从零重建
- 边属性 dict 中的 NaN 值在 `load_edges` 阶段剔除；文件清单与命名约定见 [data-model.md](data-model.md#csv-conventions)
