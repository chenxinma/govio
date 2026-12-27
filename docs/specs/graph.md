# govio.graph -- Graph Backends

Provides two graph backend implementations (FalkorDB / Ladybug) with a unified `schema` property and `query()` method.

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

## error_text.py（非法 Cypher 错误清洗）

`error_text.py`

```python
describe_cypher_error(exc: BaseException | str, *, schema_path: Path | None = None, backend: str | None = None) -> tuple[str, str | None]
```

职责：非法 Cypher 错误文本清洗的**单点**（两后端共用）。输入图层包装的
`ValueError("Generated Cypher Statement is not valid\n<内层>")`（`ladybug_graph.py` /
`falkordb_graph.py`）或原始文本，输出 `(单行原因, 提示)`：剔除包裹行 / 栈帧 /
异常链文字 / `^^^^`·`~~~` 指示符 / 整行引号包裹的 Cypher 回显；原因保留错误类别前缀与
`(line: L, offset: N)`、折叠超长期望列表、≤300 字符；提示按关键字分类（保留字撞名 /
标签或边类型不存在 / 属性名不存在 / 通用降级）。

- 消费方只有 `cli/query.py` 的 `_fail_invalid_cypher`；CLI 输出形状（stderr ≤2 行、
  stdout 空、退出码 1）与提示映射的完整契约见
  [cli.md](cli.md#非法-cypher-错误输出契约)。本模块不含打印、不退出进程。
- 后端方言差异：提示里的探针句由 `backend` 决定——Ladybug 用 `label(n)` / `label(r)`
  （`type(r)` 在 Ladybug 报 `Catalog exception: function TYPE does not exist`），
  FalkorDB 用 `labels(n)` / `type(r)`（`falkordb/falkordb:latest` 真机实测可用：
  `MATCH (n) RETURN DISTINCT labels(n) AS label` 返回数组如 `["PhysicalTable"]`）；
  `backend=None` 时只给后端无关措辞，不给 Cypher。
- 提示触发的前端事实（`falkordb/falkordb:latest` 真机实测）：
  - **FalkorDB 对不存在的节点标签/边类型不报错，返回空结果**（`MATCH ()-[r:NO_SUCH_EDGE]->()
    RETURN r` → 退出码 0、0 行），不产生 `Binder exception: Table X does not exist`；
    因而「标签/边类型不存在」分类**仅 Ladybug 侧生效**。
  - FalkorDB 语法错误的位置字段是 **`pos N`**（如 `Invalid input 'RETURN': expected ')',
    errCtx: CYPHER MATCH (n RETURN n, pos 15`），不是 Ladybug 的 `offset N`；清洗按原文
    保留 `pos N`，不归一为 `offset`。

---

## CSV Loaders

Node/edge 文件清单与命名约定见 [data-model.md](data-model.md#csv-conventions)（节点：`Datasource`、`PhysicalTable`、`Col`、`Standard`、`Metric`、`Dimension`）。

### FalkorDB Bulk Loader

`falkordb_loader.py`

```python
import_csv_to_falkordb(csv_dir, host, port, graph_name) -> None  # Full rebuild (DELETE + INSERT)
upsert_csv_to_falkordb(csv_dir, host, port, graph_name, only_entities=None) -> None  # Incremental MERGE
```

### Ladybug Loader

`ladybug_loader.py`

```python
import_csv_to_ladybug(csv_dir, db_path, buffer_pool_size, max_db_size) -> None  # Full rebuild
upsert_csv_to_ladybug(csv_dir, db_path, buffer_pool_size, max_db_size, *,
                      only_entities=None) -> None   # Incremental MERGE（only_entities 限定实体）
```

属性类型：默认列为 STRING，数值型属性列 `size`/`precision`/`scale`/`order_no` 建为 INT64
（读 CSV 时 `pd.to_numeric` 转换，缺失值兑底 0），保证 `ORDER BY order_no` 等为数值语义。
存量 STRING 列的旧 `.lbdb` 需全量重建才能获得 INT64 列。

`meta graph` 调用时 loader 的 `db_path` 传入的是**新代文件**（ladybug_generation
的 copy-on-write 流程），加载本身与代际切换解耦，loader 可对任意路径独立使用。

表头容错与旧库兼容：

- 边表按**列名**识别 `:START_ID(...)` / `:END_ID(...)`，不强制列位置（不在最前时自动重排兜底）；
  全空杂散列（如历史产物 `source,target`）丢弃并告警后导入；节点表同理按 `:ID(...)` 列名识别
- 端点列缺失时抛可读 `ValueError`（「边表表头不符合规范：应以 :START_ID(...)、:END_ID(...) 开头」），
  不透出 Ladybug Binder 裸异常
- `upsert_csv_to_ladybug` 写入前按 `TABLE_INFO` 读目标表 schema：旧版表结构缺少属性列
  （如 `node_id`）时跳过缺失列的 SET 并告警，指引用 `meta graph --mode rebuild` 全量重建
  （Ladybug 不支持 `ALTER TABLE` 就地加列，无法自动迁移）；不会再报
  `Cannot find property ... for n` 裸异常。全量重建（`import_csv_to_ladybug`）先 DROP 全部表，
  无 schema 漂移问题

### 部分实体增量（`meta graph --only`）

`upsert_csv_to_ladybug` / `upsert_csv_to_falkordb` 的可选 `only_entities`（节点标签/边类型的集合，
`None` = 全量，既有行为逐字节不变）只把所选实体的 CSV 交给 loader：不在所选集合的 CSV 不读不写，
Ladybug 侧是 copy-on-write 代际基底上的 upsert，未选中实体原样保留。`meta graph --only` 的 CLI 语义
（互斥、未知实体、assets 跳过）见 [cli.md](cli.md#--only（部分实体增量刷写）)。

**端点完整性（owner 2026-12-26 裁决：缺失硬报错、图零改动、不做隐式依赖展开）**：导入所选边之前，
先按边 CSV 表头的端点标签收集待查 `node_id`，分批（≤500）查**现图**：

- Ladybug：先 `CALL SHOW_TABLES()` 取现有表名，未建表的标签直接按空集（避免 Binder
  `Table ... does not exist` 被误判为「查询失败」）；只读打开当前代（`LadybugGraph(read_only=True)`），
  按 `MATCH (n:<Label>) WHERE n.id IN $ids RETURN n.id` 查
- FalkorDB：**真机实测口径**（falkordb/falkordb:latest，见 `tests/test_real_falkordb.py`）：
  bulk（`--mode rebuild`，`falkordb-bulk-loader --nodes-with-label`）与 upsert 两条写图路径之后
  `` n.`:ID(<Label>)` `` **都是节点属性**，值即 10 字符 `node_id`（实测
  `` MATCH (n:PhysicalTable) RETURN n.`:ID(PhysicalTable)` `` 返回 `PT11B596C1`）；`id(n)` 返回的是
  引擎内部**数字 id**（0、1、…），**不是** `node_id`。故探测分两态：属性查询非空且值均为
  非空字符串 → 直接采用；属性查询为空或异常才试 `id(n)`；`id(n)` 结果中出现任何**非字符串值**
  （或为空）→ 「无法在现图中可靠校验端点」，**绝不把数字内部 id 与 `node_id` 比较**
  （那会把全部端点误判成缺失并给出误导性指引，真实情况是校验不了）。
  早前文档称「bulk 路径 `:ID(...)` 不落为属性、故回退 `id(n)`」，那是把 `metadata/caliber.py`
  关于 Cypher 写入的注释误推广，已按实测更正。
- 图不可查（`backend: none`）时回退 `--output` 目录对应节点 CSV 的 `:ID(...)` 集合

端点门的两个失败分支（都在**校验早于 `materialize_new_gen` / upsert**，因此不推进代际、
不切换 `CURRENT`、图文件一字未动）：

- **端点缺失**（探测可靠，只是 node_id 不在现图/CSV 目录）：
  `❌ --only 端点校验失败：N 个端点 node_id 在现图/CSV 目录中不存在（示例: ≤5 条）；图未做任何改动。`
  后接「请先不带 --only 跑一次全量 meta graph 把这些节点写入后重试」→ stderr、退出码 1
- **无法可靠校验**（上一段的两态 `None`）：
  `❌ --only 端点校验失败：无法在现图中可靠校验端点 node_id（FalkorDB 节点 ID 口径不匹配或图不可查），图未做任何改动。`
  后接「请先不带 --only 跑一次全量 meta graph 重建图；若仍失败，检查 FalkorDB 版本是否把
  `:ID(<Label>)` 落为节点属性」→ stderr、退出码 1——不把「校验不了」报成「端点全部缺失」

### 图状态实测计数（import-report `graph_state`）

`graph_state.py`

```python
ladybug_graph_state(db_path, *, buffer_pool_size, max_db_size) -> dict  # 类型计数段
falkordb_graph_state(host, port, graph_name) -> dict                    # 类型计数段
ladybug_node_ids(db_path, required, *, ...) -> dict[str, set[str]]      # 端点存在性
falkordb_node_ids(host, port, graph_name, required) -> dict[str, set[str]] | None
#   FalkorDB 侧 `None` = 探测不可靠（节点 ID 口径不匹配/图不可查），不得当成空集
```

口径：

- 只统计 graphmodel 声明的实体标签（节点 `MATCH (n:<Label>)`、边 `MATCH ()-[r:<Type>]->()`），
  图中不存在的类型计 **0**（不是缺失键，也不抛错）；
- Ladybug 用聚合语句（`RETURN label(n) AS label, count(n) AS total`，边
  `RETURN label(r) ...`）只往返 2 次；FalkorDB 逐类型 `RETURN count(...)`；
- 采集时机：Ladybug 在 `switch_generation` 之后、**写锁内**用新代库文件路径查询（读者此刻也只见新代）；
  FalkorDB 在导入完成后查询；`backend: none` 不查询；
- 任何失败（库文件缺失、锁冲突、语法/引擎差异）→ `available: false` + `reason` 字符串，
  **不抛异常、不改变退出码、不影响报告落盘**（报告降级而不是失败）。
- 真机验证：`tests/test_real_falkordb.py`（`@pytest.mark.integration`，需 `GOVIO_REAL_FALKORDB=1`
  与本地 FalkorDB 服务；默认连 `localhost:16379`，可用 `GOVIO_FALKORDB_HOST` / `GOVIO_FALKORDB_PORT`
  覆盖，图名独立为 `govio_q2_it`，用例自行清理）覆盖：rebuild 后计数（PhysicalTable 4 / Col 17 /
  Datasource 1 / RELATES_TO 3 / HAS_COLUMN 17 / OWNS 4，与 ladybug 同口径）、
  `` n.`:ID(<Label>)` `` 属真实存在且 `id(n)` 为数字、`--only RELATES_TO` 端点门通过、
  端点篡改被拒（退 1）且图内计数不变（零写入）。

报告三段计数的分工（`import_counts` = CSV 行数 / `applied` = 交给 loader 的行数 /
`graph_state` = 图里实测对象数）与「`changes.skipped` ≠ 未写入图」的口径见
[cli.md](cli.md#校验报告import-reportjson)。
