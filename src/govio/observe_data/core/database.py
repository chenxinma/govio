"""数据库连接管理

按需连接：构造 DatabaseManager 不建立实际连接，首次执行 SQL / 取引擎时
才初始化对应数据源；duckdb / sqlalchemy / pandas 均按需导入。
"""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

from govio.crypto import mask_password
from govio.dbtest import ConnectionTestResult, test_connection
from govio.dburl import normalize_scheme
from govio.errors import translate_lock_error
from govio.observe_data.config import DataSourceConfig
from govio.observe_data.core.sql_guard import ensure_readonly_sql

if TYPE_CHECKING:
    import pandas as pd
    from duckdb import DuckDBPyConnection
    from sqlalchemy import Engine
    from sqlalchemy.engine import URL

# 需要归一的 SQLAlchemy scheme：无驱动限定的默认方言未随项目安装，
# trino 的 http/https 由 dbapi 的 http_scheme 控制（trino 方言只注册 trino 驱动，
# trino+http / trino+https 直接交给 create_engine 会触发 NoSuchModuleError）
_SQLALCHEMY_URL_ALIASES: dict[str, str] = {
    "mysql": "mysql+pymysql",
    "postgres": "postgresql+psycopg",
    "postgresql": "postgresql+psycopg",
}

# trino+http / trino+https 归一为 trino:// 并以 connect_args.http_scheme 指定协议
_TRINO_URL_HTTP_SCHEMES: dict[str, str] = {
    "trino+http": "http",
    "trino+https": "https",
}


def _resolve_sqlalchemy_target(url: URL) -> tuple[URL, dict[str, Any]]:
    """归一 SQLAlchemy 连接目标：返回 (URL 对象, 追加的 connect_args)。

    mysql:// -> mysql+pymysql://（默认 mysqldb 驱动未安装）；
    postgresql:// / postgres:// -> postgresql+psycopg://（项目使用 psycopg3）；
    trino+http:// / trino+https:// -> trino:// + connect_args http_scheme
    （trino 方言只注册 trino 驱动）；
    其余 URL（含已限定驱动写法）原样返回。

    scheme 改写用 URL 对象操作（url.set(drivername=...)），不做字符串拼接，
    密码随 URL 对象保留（str/repr 自动打码）。scheme 归一（剥 +driver 后缀、
    小写）复用 govio.dburl.normalize_scheme（接受裸 drivername 串），与 meta
    import-schema 的 source 分发共用同一规则。
    """
    drivername = url.drivername
    base = normalize_scheme(drivername)
    if drivername.lower() != base:
        # 已限定 +driver 写法原样返回；trino+http / trino+https 提取 http 协议
        http_scheme = _TRINO_URL_HTTP_SCHEMES.get(drivername.lower())
        if http_scheme:
            return url.set(drivername="trino"), {"http_scheme": http_scheme}
        return url, {}
    normalized = _SQLALCHEMY_URL_ALIASES.get(base)
    if normalized:
        return url.set(drivername=normalized), {}
    return url, {}


class DatabaseManager:
    """数据库连接管理器"""

    def __init__(self, datasources: dict[str, DataSourceConfig]) -> None:
        self._datasources = datasources
        self._engines: dict[str, Engine] = {}
        self._duckdb_conns: dict[str, DuckDBPyConnection] = {}
        self._duckdb_dirs: dict[str, str] = {}

    @property
    def datasources(self) -> dict[str, DataSourceConfig]:
        """已注册的数据源配置（只读副本，供调用方枚举而无需触碰私有属性）

        Returns:
            dict[str, DataSourceConfig]: 数据源名到配置的映射
        """
        return dict(self._datasources)

    def _ensure(self, name: str) -> None:
        """按需初始化指定数据源连接（首次使用时才真正连接）"""
        if name not in self._datasources:
            return
        if name in self._engines or name in self._duckdb_conns:
            return

        import duckdb
        from sqlalchemy import create_engine

        config = self._datasources[name]
        password: str | None = None
        try:
            if config.url.startswith("duckdb://"):
                # duckdb 分支不动：无凭据，文件路径直取（duckdb:// 共 9 字符）
                db_path = config.url[9:]
                if not Path(db_path).exists():
                    raise ValueError(f"目录不存在: {db_path}")
                if Path(db_path).is_dir():
                    dir_path = db_path
                    conn = duckdb.connect(":memory:")
                    conn.execute(f"SET file_search_path = '{dir_path}'")
                    self._duckdb_conns[name] = conn
                    self._duckdb_dirs[name] = dir_path
                else:
                    try:
                        conn = duckdb.connect(database=db_path, read_only=True)
                    except Exception as e:
                        lock_err = translate_lock_error(
                            e, resource=db_path, resource_kind="duckdb"
                        )
                        if lock_err is not None:
                            raise lock_err from e
                        raise
                    self._duckdb_conns[name] = conn
                    self._duckdb_dirs[name] = str(Path(db_path).parent)
            else:
                # SQLAlchemy 数据源：用 URL 对象建连（密码随对象，str/repr 自动打码）
                url_obj = config.sqlalchemy_url
                password = url_obj.password
                sa_url, extra_connect_args = _resolve_sqlalchemy_target(url_obj)
                self._engines[name] = create_engine(
                    sa_url,
                    connect_args={**extra_connect_args, **config.connect_args},
                )
        except Exception as e:
            # mask_password 兜底：URL 对象 str 已打码、resolve_credential 报错已脱敏，
            # 此处再清洗一道防驱动/解析异常内嵌密码（凭据纪律）
            raise RuntimeError(
                f"初始化数据源 '{name}' 失败: {mask_password(str(e), password)}"
            ) from e

    def get_engine(self, datasource: str) -> Engine:
        """获取数据源引擎（仅用于 SQLAlchemy 数据源）"""
        self._ensure(datasource)
        if datasource not in self._engines:
            raise ValueError(f"数据源不存在或不是 SQLAlchemy 类型: {datasource}")
        return self._engines[datasource]

    def ping(self, datasource: str) -> ConnectionTestResult:
        """测试已落盘数据源的连通性（程序化入口，不建 CLI 子命令）

        复用凭据单点（DataSourceConfig.sqlalchemy_url → resolve_credential
        解密回填 URL 对象）与 govio.dbtest.test_connection；每次独立建连即弃，
        不进 _engines/_duckdb_conns 缓存。

        Args:
            datasource: 数据源名

        Returns:
            ConnectionTestResult: ok + 一行脱敏消息（凭据解析失败同样收敛为
            ok=False 可读结果，不抛堆栈）

        Raises:
            ValueError: 数据源不存在
        """
        if datasource not in self._datasources:
            raise ValueError(f"数据源不存在: {datasource}")
        config = self._datasources[datasource]
        if config.url.startswith("duckdb://"):
            # duckdb 分支无凭据：字符串 URL 直传（与 _ensure 口径一致）
            return test_connection(config.url, connect_args=config.connect_args)
        try:
            url_obj = config.sqlalchemy_url
        except ValueError as e:
            return ConnectionTestResult(
                False, f"连不上: 数据源 '{datasource}' 凭据解析失败: {e}"
            )
        return test_connection(url_obj, connect_args=config.connect_args)

    def execute_sql(self, datasource: str, sql: str) -> pd.DataFrame:
        """执行只读 SQL 并返回 DataFrame

        并发契约：数据源只读，写入 / DDL 语句在执行前被拒绝（ValueError）。
        """
        ensure_readonly_sql(sql)
        self._ensure(datasource)
        if datasource in self._duckdb_conns:
            conn = self._duckdb_conns[datasource]
            return conn.execute(sql).df()
        if datasource in self._engines:
            from sqlalchemy import text

            engine = self._engines[datasource]
            with engine.connect() as conn:
                # 会话级只读（尽力而为，方言差异不影响白名单硬防护）
                dialect = engine.dialect.name
                with contextlib.suppress(Exception):
                    if dialect in ("mysql", "mariadb"):
                        conn.execute(text("SET SESSION TRANSACTION READ ONLY"))
                    elif dialect == "postgresql":
                        conn.execute(
                            text("SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY")
                        )
                import pandas as pd

                return pd.read_sql(text(sql), conn)
        else:
            raise ValueError(f"数据源不存在: {datasource}")
