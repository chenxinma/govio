"""并发锁错误分类与退出码契约

契约（docs/plans/2026-12-05-concurrency-locking-design.md）：

- ``GovioLockError``：锁被占用，稍后可重试 → 退出码 5
- ``GovioLockFatal``：锁问题需人工介入 → 退出码 6

Ladybug（``RuntimeError: ... Could not set lock on file``）与 DuckDB
（``IOException: Could not set lock on file``）的锁冲突统一由
:func:`translate_lock_error` 转译，不向调用方透出裸引擎异常。
"""

from __future__ import annotations

EXIT_LOCK_RETRYABLE = 5
EXIT_LOCK_FATAL = 6

# 各引擎锁冲突报错的兼容文案（统一小写匹配）
_LOCK_MARKERS = (
    "could not set lock",
    "lock on file",
    "database is locked",
    "database file is locked",
    "locked by another process",
    "resource temporarily unavailable",
)


class GovioLockError(Exception):
    """锁被占用，可稍后重试（退出码 5）"""

    def __init__(self, message: str, *, holder: str | None = None) -> None:
        self.holder = holder
        super().__init__(message)


class GovioLockFatal(Exception):
    """锁问题需人工介入（退出码 6）"""

    def __init__(self, message: str, *, holder: str | None = None) -> None:
        self.holder = holder
        super().__init__(message)


def is_lock_conflict(exc: BaseException) -> bool:
    """判断底层异常是否为文件锁冲突（Ladybug / DuckDB 报错文案兼容）

    Args:
        exc: 待判断的异常

    Returns:
        bool: 是否为锁冲突
    """
    text = str(exc).lower()
    return any(marker in text for marker in _LOCK_MARKERS)


def translate_lock_error(
    exc: Exception, *, resource: str, resource_kind: str
) -> GovioLockError | GovioLockFatal | None:
    """将引擎锁异常转译为 govio 锁错误

    ladybug 冲突（如 meta graph 写入期间的并发读）通常可重试；
    duckdb 冲突必然是外部写进程占用（govio 对数据源只读），需人工处理。

    Args:
        exc: 底层引擎异常
        resource: 被锁资源路径 / 名称
        resource_kind: 资源类型（ladybug / duckdb）

    Returns:
        转译后的锁错误；非锁冲突返回 None（调用方应继续抛出原异常）
    """
    if not is_lock_conflict(exc):
        return None
    if resource_kind == "duckdb":
        return GovioLockFatal(
            f"DuckDB 文件被写进程占用: {resource}\n"
            "govio 对数据源只读、不持有写锁，该占用来自外部程序。\n"
            "处理: 关闭外部写进程后重试；或用 'govio-cli meta meta' 导出快照离线消费。",
            holder=str(exc),
        )
    return GovioLockError(
        f"图库文件被占用: {resource}\n"
        "可能原因: 另一个 govio-cli 正在执行 meta graph 写入，"
        "或其他进程以写模式打开该库。\n"
        "处理: 稍后重试即可（写入完成后读取自动可用）。",
        holder=str(exc),
    )
