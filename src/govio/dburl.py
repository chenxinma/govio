"""数据库连接 URL scheme 归一与 source 分发（基座层共享）

scheme 归一规则单点：取 `://` 前的 scheme、剥 `+driver` 后缀、转小写
（`postgresql+psycopg://` → `postgresql`，`trino+https://` → `trino`）。
`meta import-schema` 的 source 分发与 observe 的 SQLAlchemy URL 归一
（`observe_data/core/database.py`）共用本模块，避免两处规则漂移。
"""

# 归一后 scheme → `meta meta --source` / `meta import-schema` 的 source 类型
SOURCE_BY_SCHEME: dict[str, str] = {
    "duckdb": "duckdb",
    "mysql": "mysql",
    "postgres": "postgres",
    "postgresql": "postgres",
    "trino": "trino",
}


def normalize_scheme(url: str) -> str:
    """归一 URL scheme：剥 `+driver` 后缀并转小写

    Args:
        url: 连接 URL（`scheme+driver://...`）或裸 scheme 串

    Returns:
        str: 归一后的 scheme（空输入返回空串）
    """
    scheme = url.partition("://")[0]
    return scheme.partition("+")[0].lower()


def scheme_to_source(scheme: str) -> str | None:
    """归一后 scheme → source 类型；不支持的 scheme 返回 None

    Args:
        scheme: normalize_scheme 归一后的 scheme

    Returns:
        str | None: source 类型（duckdb / mysql / postgres / trino），不支持返回 None
    """
    return SOURCE_BY_SCHEME.get(scheme)
