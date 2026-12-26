# query / observe load 回归测试套件

对 `govio-cli query` 与 `govio-cli observe load` 两条命令做端到端回归验证
（经 `govio.cli.main.main()` 真实 CLI 入口执行）。

## 测试数据（data/）

| 数据 | 说明 |
|---|---|
| `seed.sql` | DuckDB 数据源种子：`customers`（5 行，含 NULL/中文/空串/引号/负数）、`orders`（5 行，含 NULL 金额、孤儿外键、日期） |
| `graph_csv/` | FalkorDB 批量导入格式的元数据图 CSV：Datasource/PhysicalTable/Col 节点 + OWNS/HAS_COLUMN 边（中文注释），由夹具构建 `ontology.lbdb`（Ladybug） |

夹具（conftest.py）自动隔离 HOME（配置文件）与 cwd（`.govio` 输出、ObserveStore），
每条用例在独立临时目录运行，互不干扰。

## 用例清单

### query（test_query_cli.py）

> Q01–Q05（NetworkX/Python exec 后端）随 A2 后端裁剪删除，ID 保留不重排；
> query 输出形状契约由 `tests/test_skill_cli_contract.py` golden 锁定。

| ID | 用例 | 期望 |
|---|---|---|
| Q06 | Ladybug Cypher + RETURN 别名（小写 match） | 列名取别名；中文进 UTF-8 文件、stdout 全 ASCII |
| Q07 | Ladybug 跨节点关系查询 | Table-HAS_COLUMN->Col 联查结果正确 |
| Q08 | Ladybug 查询无匹配 | `Data not found.` |
| Q09 | Ladybug 非 MATCH 语句 | `Please write a MATCH query.`、退出码 1 |
| Q10 | Ladybug 非法 Cypher（括号不配对） | stderr 2 行（`❌ 查询失败: Parser exception: ...` + `   提示: ...`）、stdout 空、退出码 1、无栈帧 |
| Q10a | `RETURN ... AS desc` 撞保留字 | 原因含 offset、期望列表折叠为 `…}`；提示建议改别名/反引号 |
| Q10b | `MATCH (x:NoSuchLabel)` 节点标签不存在 | `Binder exception: Table NoSuchLabel does not exist.` + Ladybug 方言探针 `label(n)`/`label(r)` 提示（不出 `type(r)`） |
| Q10c | `MATCH ()-[r:NO_SUCH_EDGE]->()` 边类型不存在 | 同上同路径，stderr 2 行 |
| Q10d | 非法 Cypher + `GOVIO_DEBUG=1` | 额外回显 `Traceback (most recent call last)` 与原始错误，退出码仍 1 |
| Q10e | `RETURN t.no_such_prop` 属性不存在 | `Binder exception: Cannot find property ...` + 属性名拼写/`RETURN * LIMIT 1` 提示 |
| Q11 | 配置缺 `ladybug.db_path` | 报错、退出码 1 |
| Q12 | 配置文件不存在 | 提示先 onboard、退出码 1 |
| Q13 | 配置缺 `graph.backend` | 报错、退出码 1 |
| Q14 | 未知 backend | 报错、退出码 1 |

### observe load（test_load_cli.py）

| ID | 用例 | 期望 |
|---|---|---|
| L01 | `--datasource` DuckDB 加载 | success/rows/columns/column_info 契约 + parquet 落盘 + manifest 可回放 |
| L02 | `-o` JSON 输出 | records 格式；中文 UTF-8 原样、NULL→null、空串/引号/负数保留 |
| L03 | 同名覆盖加载 | 只保留最新结果 |
| L04 | 0 行结果 | 成功入库，rows=0，列结构保留 |
| L05 | `--memory` 跨 DataFrame JOIN | 已加载表注册为同名表，source_tables 完整，结果正确 |
| L06 | `--memory` 空 store + 自包含 SQL（常量 SELECT / read_csv） | success=true，source_tables=[]（issue #36） |
| L06b | `--memory` SQL 引用未加载/已释放的 DataFrame | success=false，错误指明缺失名（含空格表名），exit 1 |
| L06c | `--memory` store 非空 + 引用另一不存在的表 | 同样走「引用的 DataFrame 'x' 未加载或已释放」包装 |
| L06d | `--memory` 语法错误等非缺失表 SQL 错误 | 外层通用 `SQL 执行错误: ...` 包装，exit 1 |
| L07 | SQL 执行失败 | success=false，不落盘 |
| L08 | 数据源未配置 | success=false |
| L09 | `--datasource` 与 `--memory` 同用 | 参数互斥，退出码 2 |
| L10 | 缺必填 `--sql` | 退出码 2 |
| L11 | 配置文件不存在 | 报错、退出码 1 |

## 运行

```bash
uv run pytest tests/regression -v
```

## 不在本套件内

- **FalkorDB 后端查询**：需要运行中的 FalkorDB（Redis 协议）服务，属集成测试范畴；
  `cmd_falkordb` 与 `cmd_ladybug` 共享同一输出契约（Q06-Q10 覆盖）。
- **SQLAlchemy 数据源**（mysql 等）：需要真实数据库服务；`--datasource` 路径已由
  L01-L04 用 DuckDB 覆盖，DatabaseManager 对两类数据源走同一 `execute_sql` 返回契约。
