"""load_dataframe 工具"""

import re
from typing import Any

import duckdb

from ..core.database import DatabaseManager
from ..core.observe_store import ObserveStore
from ..core.sql_guard import ensure_readonly_sql

# DuckDB 缺失表报错中提取表名（Catalog Error: Table with name xxx does not exist!）
# 非贪婪到 " does not exist"，覆盖含空格表名（PR #37 评审条 3）
_MISSING_TABLE_RE = re.compile(r"Table with name (.+?) does not exist")


def load_dataframe(
    store: ObserveStore,
    db_manager: DatabaseManager,
    datasource: str,
    name: str,
    sql: str,
) -> dict[str, Any]:
    """加载 DataFrame 到内存

    Args:
        store: DataFrame 存储
        db_manager: 数据库管理器
        datasource: 数据源名称
        name: DataFrame 名称
        sql: 查询 SQL

    Returns:
        加载结果
    """
    try:
        df = db_manager.execute_sql(datasource, sql)
        info = store.store(name, df, datasource, sql)
        result = {
            "success": True,
            "name": info.name,
            "rows": info.rows,
            "columns": info.columns,
            "column_info": info.column_info,
        }
    except ValueError as e:
        return {"success": False, "error": str(e)}
    except Exception as e:
        return {"success": False, "error": f"SQL 执行错误: {e!s}"}
    return result


def load_from_memory(
    store: ObserveStore,
    name: str,
    sql: str,
) -> dict[str, Any]:
    """在内存 DuckDB 上执行 SQL 查询

    将 ObserveStore 中所有注册的 DataFrame 加载进 DuckDB 内存，
    按名称注册为表后执行 SQL 查询。store 里有几个就注册几个（允许 0 个），
    自包含 SQL（read_csv / parquet_scan / 常量 SELECT 等）不依赖已加载
    DataFrame，空 store 下同样可执行（issue #36）；SQL 引用了未注册的表
    时由 DuckDB 报错，包装为「引用的 DataFrame 'x' 未加载或已释放」。

    Args:
        store: DataFrame 存储
        name: 新 DataFrame 名称
        sql: 查询 SQL

    Returns:
        加载结果
    """
    try:
        ensure_readonly_sql(sql)
        df_dict: dict[str, Any] = {}
        for info in store.list():
            df = store.get(info.name)
            if df is not None:
                df_dict[info.name] = df

        conn = duckdb.connect(":memory:")
        for tbl_name, tbl_df in df_dict.items():
            conn.register(tbl_name, tbl_df)
        try:
            result_df = conn.execute(sql).df()
        except duckdb.Error as e:
            # 缺失表 → 可读性包装；其余 SQL 错误交给外层通用处理
            missing = _MISSING_TABLE_RE.search(str(e))
            if missing is None:
                raise
            return {
                "success": False,
                "error": f"引用的 DataFrame '{missing.group(1)}' 未加载或已释放",
            }

        result_info = store.store(name, result_df, "memory", sql)

        return {
            "success": True,
            "name": result_info.name,
            "rows": result_info.rows,
            "columns": result_info.columns,
            "column_info": result_info.column_info,
            "source_tables": list(df_dict.keys()),
        }
    except ValueError as e:
        return {"success": False, "error": str(e)}
    except Exception as e:
        return {"success": False, "error": f"SQL 执行错误: {e!s}"}
