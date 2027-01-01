# Configuration

## Config File Locations

| File | Path | Purpose |
|---|---|---|
| Main config | `~/.govio/config.yaml` | Graph backend, datasources, global settings |
| Observe store | `.govio/observe/` | DataFrame persistence (parquet + manifest) |

Managed by `ConfigManager` in `govio.cli.config`.

## Main Config Schema (Nested Format)

```yaml
# Graph backend section
graph:
  backend: "falkordb"  # or "ladybug"

  # FalkorDB config (if backend == "falkordb")
  falkordb:
    host: "localhost"
    port: 6379
    graph: "ontology"

  # Ladybug config (if backend == "ladybug")
  ladybug:
    db_path: "ontology.lbdb"
    buffer_pool_size: 268435456   # 256MB, optional
    max_db_size: 1073741824       # 1GB, optional

# Datasources for observe module
datasources:
  mydb:
    url: "mysql+pymysql://user:****@host/db"
    connect_args:
      ssl: true
    encrypted_password: "gAAAAA..."  # auto-encrypted on first load
  local_duckdb:
    url: "duckdb://path/to/data"
```

### Auto-migration

`ConfigManager.load()` automatically migrates:

**Plaintext passwords → encrypted storage**: Passwords embedded in datasource URLs are extracted and encrypted via `govio.crypto.extract_and_encrypt`（凭据「提取加密」单点，与 onboard 写入共用）, stored in the `encrypted_password` field. The URL is masked. A backup is saved to `config.yaml.bak`.

> 历史配置段 `graph.networkx`（networkx 后端）已随 0.9.0 后端裁剪废弃，不提供迁移：
> 存量配置落到 `不支持的 backend` 校验报错，由用户重跑 `onboard --backend ladybug` 重建。

## 凭据单点与解析规则（govio.crypto）

凭据逻辑收敛为 `govio/crypto.py` 的两个单点函数（round10 P1）；存储格式不变
（`url` 脱敏 `***` + `encrypted_password` + `connect_args`），既有配置文件向后兼容、无需迁移：

| 方向 | 单点函数 | 使用方 |
|---|---|---|
| 提取加密（URL → 脱敏 + 密文） | `extract_and_encrypt(url) -> dict` | `ConfigManager._migrate_passwords`（迁移）、`onboard._encrypt_url_password`（写入） |
| 解密回填（脱敏 + 密文 → 建连） | `resolve_credential(ds_name, url, encrypted_password) -> (sqlalchemy.URL, password \| None)` | `cli/meta/commands.py::_resolve_connection_url`（import-schema）、`DataSourceConfig.sqlalchemy_url`（observe） |

`resolve_credential` 解析规则（两条链路一致，消除旧 resolved_url / _resolve_connection_url 的边界不一致）：

1. URL 已带明文密码（手工配置未脱敏）→ 直接使用，不重复回填；返回的 URL 对象与明文密码均为 **percent-decoded 形态**（配置写 `p%40ss` 时 `URL.password` 返回 `p@ss`——解码形态才是交给驱动的真实密码；旧 `_resolve_connection_url` 曾返回 `parse_password_from_url` 原样串 `p%40ss`，该语义变化经 PR #39 评审判定方向正确并由用例钉住）；
2. 脱敏 URL（密码位 `***`）缺 `encrypted_password` → 可读报错（提示重新 `onboard --add-datasource --overwrite`），不再静默返回含 `***` 的 URL 让 create_engine 难解地失败；
3. 解密失败（密钥不匹配 / 密文损坏）→ 可读报错，不回显密文/密码；
4. 无密码位且无密文（如 trino trust 认证）→ URL 原样、密码 `None`；
5. URL 无密码位但有 `encrypted_password`（`onboard --password` 独立存储形态）→ `URL.set(password=...)` 回填（percent-encoding 由 SQLAlchemy 处理，特殊字符密码往返无损）。

运行期密码去字符串化：`resolve_credential` 返回 SQLAlchemy `URL` 对象而非明文 URL 字符串——
`str()`/`repr()` 自动打码（`***`），`create_engine(URL 对象)` 不再经手明文密码字符串；
`onboard --password` 不再拼接 URL（旧 `_attach_password` 对特殊字符密码不编码直接拼接，
已删除）。报错文本仍由 `mask_password` 兜底脱敏（驱动层异常不受 URL 对象打码保护）。
添加数据源与 `onboard --test-datasource` 的独立密码 URL 预检复用 `onboard._validate_password_url`，
拒绝规则与脱敏文案一致；两入口分别保留 `ValueError` 与 stderr/退出码 1 的边界。
`make_url` 在 `resolve_credential` 内为函数内导入（基座层不新增模块级 sqlalchemy 依赖，
import-linter 契约不变）。

## Validation Rules

| Field | Required | Rule |
|---|---|---|
| `graph.backend` | Yes | `"falkordb"` or `"ladybug"` |
| `graph.falkordb.host` | If backend=falkordb | -- |
| `graph.falkordb.port` | If backend=falkordb | -- |
| `graph.falkordb.graph` | If backend=falkordb | -- |
| `graph.ladybug.db_path` | If backend=ladybug | -- |
| `datasources.*` | No | Each entry must have `url` key |

## Graph Model Alignment

`config.yaml` 的 `datasources` 与图模型中的 `Datasource` 节点是两个独立概念，仅靠 `datasource_name` 名字契约关联：

- `config.datasources` 是 **observe 运行时连接配置**，只管可达性
- `Datasource` 节点是 **治理侧信息记录**（`datasource_name` / `name` / `source_type` / `filter`），不保存任何连接或可达性状态
- 两者没有同步要求：连接配置的增删改不要求更新图，反之亦然

## Datasource URL Formats

scheme 匹配大小写不敏感；归一规则由 `_resolve_sqlalchemy_target`（URL 对象进 / URL 对象出，scheme 改写用 `url.set(drivername=...)`）统一处理，与 [observe-data.md](observe-data.md#url-scheme-normalization) 的归一表一致。

| Type | URL Pattern | Notes |
|---|---|---|
| MySQL | `mysql://user:pass@host:3306/db` 或 `mysql+pymysql://...` | 经 SQLAlchemy；裸 `mysql://` 归一为 `mysql+pymysql://`（默认 mysqldb 驱动未安装） |
| PostgreSQL | `postgresql://user:pass@host:5432/db`、`postgres://...` 或 `postgresql+psycopg://...` | 经 SQLAlchemy；`postgresql://` / `postgres://` 归一为 `postgresql+psycopg://`（项目使用 psycopg3） |
| DuckDB file | `duckdb://path/to/file.duckdb` | DuckDB 直连 |
| DuckDB dir | `duckdb://path/to/directory` | 使用 `SET file_search_path` |
| Trino | `trino://user@host/catalog/schema`、`trino+http://...`、`trino+https://...` | 经 trino-python-client；`trino+http(s)://` 归一为 `trino://` 并以 `connect_args.http_scheme` 指定协议（`config.connect_args` 同名键优先） |

## Observe Store Paths

```
.govio/
  observe/
    manifest.json          # DataFrame registry
    dataframes/
      {name}.parquet       # Stored DataFrames
  output-{timestamp}.json  # Query results > 20 rows
  logs/
    query_{YYYYMMDD}.log   # Query logs
```

## Datasource Declaration File

`meta meta`（TDS 模式）与 `meta recommend` 使用的治理侧声明文件（示例路径 `data/datasource.json`），schema 见 [metadata.md](metadata.md#datasource-schema-datasource_schemajson)，可用 `govio-cli meta schema datasource` 输出。

```json
{
  "version": "1.0",
  "datasources": [
    {
      "datasource_name": "hr_prod",
      "comment": "人力资源生产库",
      "source_type": "oracle",
      "filter": {
        "schemas": ["ihrodb", "IHRO_BILL"],
        "include_tables": ["*"],
        "exclude_tables": ["tmp_*", "bak_*"]
      }
    }
  ]
}
```

- `filter.schemas` 决定 TDS 导入的抽取范围；同一 schema 不得归属多个 datasource
- `include_tables` / `exclude_tables` 为 `fnmatch` glob，大小写不敏感，exclude 优先
- 首版初始数据已由 `data/app_map.json` 转换生成 `data/datasource.json`：按系统分组聚合 `schema` 为 `filter.schemas`；`datasource_name` 为英文标识（与 observe 的 `config.datasources` key 对齐），`comment` 保留中文系统名，`source_type` 已人工标注

## Relationship JSON Format

```json
{
  "version": "1.0",
  "relationships": [
    {
      "source": {"PhysicalTable": "hr_prod.ihrodb.employee", "Cols": ["dept_id"]},
      "target": {"PhysicalTable": "hr_prod.ihrodb.department", "Cols": ["dept_id"]},
      "relationship_type": "one_to_many",
      "description": "..."
    }
  ]
}
```

Valid `relationship_type` values: `one_to_one`, `one_to_many`, `many_to_one`, `many_to_many`

完整结构约束见 [metadata.md](metadata.md#relationship-schema-relationship_schemajson)；`govio-cli meta schema relationship` 可输出该 schema。

## Metric JSON Format

See [metadata.md](metadata.md#metric-schema-metric_schemajson) for the full JSON Schema definition.
