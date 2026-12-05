"""并发契约测试（docs/plans/2026-12-05-concurrency-locking-design.md）

覆盖：
- 引擎锁异常 → GovioLockError（可重试，退出码 5）/ GovioLockFatal（需人工，退出码 6）转译
- GraphFactory 读路径默认 READ_ONLY 打开（Ladybug 多进程读合法）
- main() 退出码契约（5 / 6）
- 数据源 SQL 只读防护（白名单）
"""

import duckdb
import pytest

from govio.core.graph_factory import GraphFactory
from govio.errors import (
    EXIT_LOCK_FATAL,
    EXIT_LOCK_RETRYABLE,
    GovioLockError,
    GovioLockFatal,
    is_lock_conflict,
    translate_lock_error,
)
from govio.metadata.duckdb_loader import DuckDBLoader
from govio.observe_data.core.sql_guard import ensure_readonly_sql

# ---------------------------------------------------------------------------
# 错误转译
# ---------------------------------------------------------------------------


def test_ladybug_lock_conflict_is_retryable():
    exc = RuntimeError("IO exception: Could not set lock on file : /tmp/x.lbdb")
    err = translate_lock_error(exc, resource="/tmp/x.lbdb", resource_kind="ladybug")
    assert isinstance(err, GovioLockError)
    assert "稍后重试" in str(err)
    assert err.holder is not None


def test_duckdb_lock_conflict_is_fatal():
    exc = RuntimeError('IO Error: Could not set lock on file "x.duckdb"')
    err = translate_lock_error(exc, resource="x.duckdb", resource_kind="duckdb")
    assert isinstance(err, GovioLockFatal)
    assert "外部" in str(err)


def test_non_lock_error_returns_none():
    assert (
        translate_lock_error(
            ValueError("syntax error"), resource="x", resource_kind="ladybug"
        )
        is None
    )


@pytest.mark.parametrize(
    "message",
    [
        "IO Error: Could not set lock on file",
        "database is locked",
        "Resource temporarily unavailable",
    ],
)
def test_is_lock_conflict_variants(message):
    assert is_lock_conflict(OSError(message))


def test_is_lock_conflict_negative():
    assert not is_lock_conflict(ValueError("Binder Error: table not found"))


# ---------------------------------------------------------------------------
# GraphFactory 读写分离
# ---------------------------------------------------------------------------


def test_graph_factory_ladybug_defaults_read_only(monkeypatch):
    captured: dict = {}

    class StubLadybug:
        def __init__(self, db_path, **kwargs):
            captured["db_path"] = db_path
            captured.update(kwargs)

    monkeypatch.setattr("govio.core.graph_factory.LadybugGraph", StubLadybug)
    GraphFactory.create({"backend": "ladybug", "ladybug": {"db_path": "x.lbdb"}})
    assert captured["read_only"] is True


def test_graph_factory_ladybug_write_mode_passthrough(monkeypatch):
    captured: dict = {}

    class StubLadybug:
        def __init__(self, db_path, **kwargs):
            captured["db_path"] = db_path
            captured.update(kwargs)

    monkeypatch.setattr("govio.core.graph_factory.LadybugGraph", StubLadybug)
    GraphFactory.create(
        {"backend": "ladybug", "ladybug": {"db_path": "x.lbdb"}}, read_only=False
    )
    assert captured["read_only"] is False


# ---------------------------------------------------------------------------
# DuckDBLoader 锁转译
# ---------------------------------------------------------------------------


def test_duckdb_loader_lock_conflict_is_fatal(monkeypatch, tmp_path):
    db_path = str(tmp_path / "x.duckdb")

    def raise_locked(*args, **kwargs):
        raise RuntimeError(f'IO Error: Could not set lock on file "{db_path}"')

    monkeypatch.setattr(duckdb, "connect", raise_locked)
    loader = DuckDBLoader(db_path, ["main"])
    with pytest.raises(GovioLockFatal):
        loader.load_tables()


def test_duckdb_loader_reuses_connection(monkeypatch, tmp_path):
    db_path = str(tmp_path / "x.duckdb")
    duckdb.connect(db_path).close()  # 先建库文件（只读连接要求文件存在）
    calls: list = []
    real_connect = duckdb.connect

    def counting_connect(*args, **kwargs):
        calls.append(args)
        return real_connect(*args, **kwargs)

    monkeypatch.setattr(duckdb, "connect", counting_connect)
    loader = DuckDBLoader(db_path, ["main"])
    try:
        loader.load_tables()
        loader.load_columns()
    finally:
        loader.close()
    assert len(calls) == 1


# ---------------------------------------------------------------------------
# main() 退出码契约
# ---------------------------------------------------------------------------


def test_main_lock_error_exits_5(monkeypatch):
    import importlib

    cli_main = importlib.import_module("govio.cli.main")

    def raise_lock():
        raise GovioLockError("图库文件被占用: x.lbdb")

    monkeypatch.setattr(cli_main, "_dispatch", raise_lock)
    with pytest.raises(SystemExit) as excinfo:
        cli_main.main()
    assert excinfo.value.code == EXIT_LOCK_RETRYABLE


def test_main_lock_fatal_exits_6(monkeypatch):
    import importlib

    cli_main = importlib.import_module("govio.cli.main")

    def raise_fatal():
        raise GovioLockFatal("DuckDB 文件被写进程占用: x.duckdb")

    monkeypatch.setattr(cli_main, "_dispatch", raise_fatal)
    with pytest.raises(SystemExit) as excinfo:
        cli_main.main()
    assert excinfo.value.code == EXIT_LOCK_FATAL


# ---------------------------------------------------------------------------
# SQL 只读防护
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT 1",
        "select * from t",
        "WITH x AS (SELECT 1) SELECT * FROM x",
        "SHOW TABLES",
        "DESCRIBE t",
        "EXPLAIN SELECT 1",
        "VALUES (1, 2)",
        "SELECT 1;",  # 尾分号
        "SELECT 1; SELECT 2",  # 多条只读
        "SELECT * FROM t WHERE note = 'drop table x'",  # 字符串内关键字
        "-- 注释\nSELECT 1",
        "SELECT /* 注释 */ 1",
    ],
)
def test_readonly_sql_allowed(sql):
    assert ensure_readonly_sql(sql) == sql


@pytest.mark.parametrize(
    "sql",
    [
        "INSERT INTO t VALUES (1)",
        "UPDATE t SET a = 1",
        "DELETE FROM t",
        "MERGE INTO t USING s ON t.id = s.id",
        "DROP TABLE t",
        "CREATE TABLE t (a INT)",
        "ALTER TABLE t ADD COLUMN a INT",
        "COPY t FROM 'x.csv'",
        "ATTACH 'other.duckdb'",
        "PRAGMA database_list",
        "SET memory_limit = '1GB'",
        "VACUUM",
        "SELECT 1; DROP TABLE t",  # 夹带写语句
        "  /* 注释 */ DROP TABLE t",  # 注释绕过
        "WITH x AS (SELECT 1) DELETE FROM t",  # WITH 后接写
        "",
        "   ",
    ],
)
def test_write_sql_rejected(sql):
    with pytest.raises(ValueError, match=r"只读|SQL 为空"):
        ensure_readonly_sql(sql)
