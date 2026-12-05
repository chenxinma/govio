from typing import Self

import duckdb
import pandas as pd

from govio.errors import translate_lock_error

from .database import MetadataLoader
from .datasource import qualify


class DuckDBLoader(MetadataLoader):
    """Load metadata from a local DuckDB file.

    Reads table and column metadata directly from a .duckdb file using the
    duckdb Python library, without SQLAlchemy.  Produces DataFrames with the
    same column schema as TDSLoader but uses ``DUCKDB_TABLE`` / ``DUCKDB_COLUMN``
    as ``data_entity_type``.

    并发契约（docs/plans/2026-12-05-concurrency-locking-design.md）：
    govio 对数据源只读，连接以 ``read_only=True`` 打开且一次导入复用同一连接；
    被外部写进程占用时抛 ``GovioLockFatal``（退出码 6）。
    """

    def __init__(
        self, db_path: str, schemas: list[str], datasource_name: str = ""
    ) -> None:
        self.db_path = db_path
        self.schemas = schemas
        self.datasource_name = datasource_name
        self._conn: duckdb.DuckDBPyConnection | None = None

    def _get_conn(self) -> duckdb.DuckDBPyConnection:
        """获取只读连接（一次导入复用同一连接，降低锁开销）

        Returns:
            duckdb.DuckDBPyConnection: 只读连接

        Raises:
            GovioLockFatal: 文件被外部写进程占用
        """
        if self._conn is None:
            try:
                self._conn = duckdb.connect(self.db_path, read_only=True)
            except Exception as e:
                lock_err = translate_lock_error(
                    e, resource=self.db_path, resource_kind="duckdb"
                )
                if lock_err is not None:
                    raise lock_err from e
                raise
        return self._conn

    def close(self) -> None:
        """释放只读连接"""
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def list_schemas(self) -> list[tuple[str, int]]:
        """列出文件中可导入的 schema 及其表数量（只读）。

        排除 DuckDB 内部 schema（information_schema / pg_catalog 以及
        system / temp 目录），用于 ``--schemas`` 写错时的错误提示。

        Returns:
            list[tuple[str, int]]: (schema 名, 表数量)，按 schema 名排序

        Raises:
            GovioLockFatal: 文件被外部写进程占用
        """
        conn = self._get_conn()
        rows = conn.execute(
            """
            SELECT s.schema_name, COUNT(t.table_name) AS table_count
            FROM duckdb_schemas() s
            LEFT JOIN duckdb_tables() t
                ON t.database_name = s.database_name
                AND t.schema_name = s.schema_name
            WHERE s.database_name NOT IN ('system', 'temp')
                AND s.schema_name NOT IN ('information_schema', 'pg_catalog')
            GROUP BY 1
            ORDER BY 1
            """,
        ).fetchall()
        return [(str(name), int(count)) for name, count in rows]

    def load_tables(self) -> pd.DataFrame:
        conn = self._get_conn()
        df = conn.execute(
            """
            SELECT schema_name || '.' || table_name AS full_table_name,
                   schema_name AS "schema",
                   table_name AS table_name,
                   COALESCE(comment, table_name) AS "name",
                   'DUCKDB_TABLE' AS data_entity_type,
                   '' AS database_name
            FROM duckdb_tables()
            WHERE schema_name IN (SELECT unnest(?))
            ORDER BY schema_name, table_name
            """,
            [self.schemas],
        ).fetchdf()
        if self.datasource_name:
            df["full_table_name"] = [
                qualify(self.datasource_name, ftn) for ftn in df["full_table_name"]
            ]
        return df

    def load_columns(self) -> pd.DataFrame:
        conn = self._get_conn()
        df = conn.execute(
            """
            SELECT c.table_schema || '.' || c.table_name || '.' || c.column_name AS "column",
                   c.column_name AS column_name,
                   COALESCE(dc.comment, c.column_name) AS "name",
                   c.table_schema || '.' || c.table_name AS full_table_name,
                   'DUCKDB_COLUMN' AS data_entity_type,
                   c.data_type AS dtype,
                   0 AS "size",
                   0 AS "precision",
                   0 AS "scale",
                   c.ordinal_position AS order_no,
                   c.data_type AS data_type
            FROM information_schema.columns c
            LEFT JOIN duckdb_columns() dc
                ON dc.schema_name = c.table_schema
                AND dc.table_name = c.table_name
                AND dc.column_name = c.column_name
            WHERE c.table_schema IN (SELECT unnest(?))
            ORDER BY c.table_schema, c.table_name, c.ordinal_position
            """,
            [self.schemas],
        ).fetchdf()
        if self.datasource_name:
            df["full_table_name"] = [
                qualify(self.datasource_name, ftn) for ftn in df["full_table_name"]
            ]
            df["column"] = [qualify(self.datasource_name, col) for col in df["column"]]
        return df
