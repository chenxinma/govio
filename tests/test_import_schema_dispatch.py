"""meta import-schema 全数据源分发测试（issue #30 / N1）。

覆盖：
1. scheme 归一与 source 分发表（govio.dburl：剥 +driver 后缀 + 小写）
2. 脱敏 URL + encrypted_password 的密码回填（打桩 Loader，不真连库）
3. FRD §5 六类配置/连接错误分支（一行式 ❌ 报错 + 退出码 1 + 不抛堆栈）
4. 凭据泄漏断言：stdout / stderr / 日志不含明文密码（凭据纪律核心约束）
5. DuckDB 路径零回归（含 --schemas 校验与可导入 schema 列表提示）
"""

import argparse
import logging
import secrets

import duckdb
import pandas as pd
import pymysql.err
import pytest
from sqlalchemy.engine import URL

from govio import crypto
from govio.cli.meta import cmd_import_schema
from govio.cli.meta import commands as meta_commands
from govio.cli.meta import common as meta_common
from govio.cli.meta import graph_ops as meta_graph_ops
from govio.dburl import normalize_scheme, scheme_to_source

# 明文密码运行期生成（GitGuardian 安全门：不落明文字面量），仅存在于测试
# 进程内存，泄漏断言针对 stdout / stderr / 日志
PASSWORD = secrets.token_urlsafe(12)

MYSQL_URL_MASKED = "mysql+pymysql://root:***@db.example.com:3306/appdb"
PG_URL_MASKED = "postgresql+psycopg://pg:***@pg.example.com:5432/appdb"


class StubConfigManager:
    """打桩 ConfigManager：返回指定配置（不读 ~/.govio/config.yaml）"""

    def __init__(self, config: dict):
        self._config = config

    def exists(self) -> bool:
        return True

    def load(self) -> dict:
        return self._config


def _stub_config(monkeypatch, extra: dict | None = None) -> dict:
    config: dict = {}
    if extra:
        config.update(extra)

    def _stub_config_manager():
        return StubConfigManager(config)

    monkeypatch.setattr(meta_commands, "ConfigManager", _stub_config_manager)
    monkeypatch.setattr(meta_graph_ops, "ConfigManager", _stub_config_manager)
    return config


def _stub_graph_ops(monkeypatch) -> dict:
    """打桩图管线（图更新 / assets / 校验报告），只验证分发与导出。"""
    calls: dict = {}

    def fake_update_graph(*_args, **_kwargs) -> bool:
        calls["graph"] = True
        return True

    monkeypatch.setattr(meta_commands, "_update_graph", fake_update_graph)
    monkeypatch.setattr(
        meta_commands,
        "_generate_assets",
        lambda *a, **kw: calls.setdefault("assets", True),
    )
    monkeypatch.setattr(
        meta_commands,
        "_write_import_report",
        lambda *a, **kw: calls.setdefault("report", True),
    )
    return calls


@pytest.fixture
def fake_key(tmp_path, monkeypatch):
    """真实 Fernet 密钥落 tmp（不触碰 ~/.govio/.key）。"""
    monkeypatch.setattr(crypto, "DEFAULT_KEY_PATH", tmp_path / ".key")
    return tmp_path / ".key"


def _encrypted(password: str = PASSWORD) -> str:
    return crypto.encrypt_value(password)


def _table_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "full_table_name": ["ds.appdb.orders"],
            "schema": ["appdb"],
            "table_name": ["orders"],
            "name": ["订单"],
            "data_entity_type": ["MYSQL_TABLE"],
            "database_name": ["appdb"],
        }
    )


def _column_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "column": ["ds.appdb.orders.id"],
            "column_name": ["id"],
            "name": ["主键"],
            "full_table_name": ["ds.appdb.orders"],
            "data_entity_type": ["MYSQL_COLUMN"],
            "dtype": ["bigint"],
            "size": [0],
            "precision": [0],
            "scale": [0],
            "order_no": [1],
            "data_type": ["bigint"],
        }
    )


class FakeLoader:
    """打桩元数据加载器：记录构造参数并返回固定表/列 DataFrame。"""

    def __init__(self, call_sink: dict, source: str, *args, **kwargs) -> None:
        call_sink[source] = {"args": args, "kwargs": kwargs}
        self._tables = _table_df()
        self._columns = _column_df()

    def close(self) -> None:
        pass

    @property
    def PhysicalTable(self) -> pd.DataFrame:
        return self._tables.copy()

    @property
    def Col(self) -> pd.DataFrame:
        return self._columns.copy()


@pytest.fixture
def loader_calls(monkeypatch) -> dict:
    """把 meta_common 的三个加载器类替换为记录构造参数的桩。"""
    calls: dict = {}
    for source, attr in [
        ("mysql", "MysqlLoader"),
        ("postgres", "PostgresLoader"),
        ("trino", "TrinoLoader"),
    ]:
        monkeypatch.setattr(
            meta_common,
            attr,
            lambda *a, _s=source, **kw: FakeLoader(calls, _s, *a, **kw),
        )
    return calls


def _import_args(ds_name: str, schemas: str = "appdb", **kw) -> argparse.Namespace:
    base = {
        "datasource": ds_name,
        "schemas": schemas,
        "output": None,
        "assets_dir": None,
        "mode": "update",
        "report": None,
        "wait": None,
        "fail_fast": False,
    }
    base.update(kw)
    return argparse.Namespace(**base)


# ---------------------------------------------------------------------------
# scheme 归一与 source 分发表
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("postgresql+psycopg://u:p@h:5432/db", "postgresql"),
        ("postgres+psycopg://u:p@h:5432/db", "postgres"),
        ("trino+https://u@h:8443/catalog", "trino"),
        ("trino+http://u@h:8080/catalog", "trino"),
        ("mysql+pymysql://u:p@h:3306/db", "mysql"),
        ("mysql://u:p@h:3306/db", "mysql"),
        ("POSTGRESQL+PSYCOPG://u:p@h:5432/db", "postgresql"),
        ("duckdb:///data/x.duckdb", "duckdb"),
        ("", ""),
    ],
)
def test_normalize_scheme_strips_driver_suffix(url, expected):
    """normalize_scheme 剥 +driver 后缀并小写（归一规则单点）。"""
    assert normalize_scheme(url) == expected


@pytest.mark.parametrize(
    ("scheme", "expected"),
    [
        ("duckdb", "duckdb"),
        ("mysql", "mysql"),
        ("postgres", "postgres"),
        ("postgresql", "postgres"),
        ("trino", "trino"),
        ("oracle", None),
        ("hive", None),
        ("sqlite", None),
        ("", None),
    ],
)
def test_scheme_to_source_dispatch_table(scheme, expected):
    """分发表：受支持 scheme → source；其余返回 None。"""
    assert scheme_to_source(scheme) == expected


def test_scheme_normalization_shared_with_observe():
    """observe 的 SQLAlchemy URL 归一与 meta 分发共用 govio.dburl（无第二份规则）。"""
    from govio.observe_data.core import database as observe_database

    assert observe_database.normalize_scheme is normalize_scheme
    assert (
        scheme_to_source(normalize_scheme("trino+https://u@h:8443/catalog")) == "trino"
    )


# ---------------------------------------------------------------------------
# 密码回填（FRD §4）
# ---------------------------------------------------------------------------


def test_resolve_connection_url_backfills_masked_password(fake_key):
    """脱敏 URL + encrypted_password → URL 对象（密码回填、str 自动打码）。"""
    db_path, secret = meta_commands._resolve_connection_url(
        "mydb", MYSQL_URL_MASKED, _encrypted()
    )
    assert isinstance(db_path, URL)
    assert db_path.password == PASSWORD
    assert secret == PASSWORD
    assert PASSWORD not in str(db_path)  # str/repr 自动打码


def test_resolve_connection_url_keeps_plaintext_password_in_url(fake_key):
    """URL 已带明文密码时直接使用，不重复回填（返回 URL 对象）。"""
    url = "mysql+pymysql://root:plain-pw@db.example.com:3306/appdb"
    db_path, secret = meta_commands._resolve_connection_url("mydb", url, _encrypted())
    assert isinstance(db_path, URL)
    assert db_path.password == "plain-pw"
    assert secret == "plain-pw"


def test_resolve_connection_url_without_credentials_returns_url():
    """无密码位且无 encrypted_password：URL 对象原样返回（如 trust 认证）。"""
    url = "trino://analyst@h:8080/hive"
    db_path, secret = meta_commands._resolve_connection_url("mydb", url, None)
    assert isinstance(db_path, URL)
    assert db_path.render_as_string(hide_password=False) == url
    assert secret is None


@pytest.mark.parametrize(
    ("masked_url", "expected_source", "loader_key"),
    [
        ("mysql+pymysql://root:***@db.example.com:3306/appdb", "mysql", "mysql"),
        (
            "postgresql+psycopg://pg:***@pg.example.com:5432/appdb",
            "postgres",
            "postgres",
        ),
        ("postgres+psycopg://pg:***@pg.example.com:5432/appdb", "postgres", "postgres"),
        ("trino+https://analyst:***@trino.example.com:8443/hive", "trino", "trino"),
    ],
)
def test_import_schema_dispatches_source_and_backfills_password(
    masked_url,
    expected_source,
    loader_key,
    loader_calls,
    fake_key,
    tmp_path,
    monkeypatch,
):
    """按归一 scheme 分发 source，loader 收到回填后的连接参数（不真连库）。"""
    _stub_config(
        monkeypatch,
        {
            "datasources": {
                "mydb": {"url": masked_url, "encrypted_password": _encrypted()}
            }
        },
    )
    _stub_graph_ops(monkeypatch)

    cmd_import_schema(_import_args("mydb", output=str(tmp_path / "out")))

    assert set(loader_calls) == {loader_key}
    kwargs = loader_calls[loader_key]["kwargs"]
    if loader_key == "trino":
        assert kwargs["auth"]._password == PASSWORD
        assert kwargs["http_scheme"] == "https"  # +driver 后缀语义经回填保留
        assert kwargs["catalog"] == "hive"
    else:
        assert kwargs["password"] == PASSWORD


# ---------------------------------------------------------------------------
# FRD §5 配置/连接错误分支
# ---------------------------------------------------------------------------


def test_import_schema_unknown_datasource_lists_configured(monkeypatch, capsys):
    """分支 1：数据源名不存在 → 列出已配置数据源名并提示 onboard。"""
    _stub_config(
        monkeypatch,
        {
            "datasources": {
                "alpha": {"url": "duckdb://x"},
                "beta": {"url": "duckdb://y"},
            }
        },
    )

    with pytest.raises(SystemExit) as exc:
        cmd_import_schema(_import_args("gamma"))
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "gamma" in err
    assert "alpha" in err and "beta" in err
    assert "onboard --add-datasource" in err


def test_import_schema_missing_url_names_config_item(monkeypatch, capsys):
    """分支 2：URL 缺失/为空 → 指出配置项。"""
    _stub_config(monkeypatch, {"datasources": {"mydb": {"url": ""}}})

    with pytest.raises(SystemExit) as exc:
        cmd_import_schema(_import_args("mydb"))
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "config.datasources.mydb.url" in err


def test_import_schema_masked_url_without_encrypted_password(monkeypatch, capsys):
    """分支 3：脱敏 URL 且缺 encrypted_password → 提示重新配置凭据。"""
    _stub_config(monkeypatch, {"datasources": {"mydb": {"url": MYSQL_URL_MASKED}}})

    with pytest.raises(SystemExit) as exc:
        cmd_import_schema(_import_args("mydb"))
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "encrypted_password" in err
    assert "onboard --add-datasource --overwrite" in err


def test_import_schema_decrypt_failure_does_not_echo_secret(
    monkeypatch, capsys, tmp_path
):
    """分支 4：解密失败（密钥不匹配）→ 提示重新配置，不回显密文/密码。"""
    monkeypatch.setattr(crypto, "DEFAULT_KEY_PATH", tmp_path / "key-a")
    ciphertext = _encrypted()
    monkeypatch.setattr(crypto, "DEFAULT_KEY_PATH", tmp_path / "key-b")
    _stub_config(
        monkeypatch,
        {
            "datasources": {
                "mydb": {"url": MYSQL_URL_MASKED, "encrypted_password": ciphertext}
            }
        },
    )

    with pytest.raises(SystemExit) as exc:
        cmd_import_schema(_import_args("mydb"))
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "解密失败" in err
    assert "onboard --add-datasource --overwrite" in err
    assert PASSWORD not in err
    assert ciphertext not in err


def test_import_schema_unsupported_scheme_lists_types_and_fallback(
    monkeypatch, capsys, fake_key
):
    """分支 5：scheme 不在支持清单 → 列支持类型并提示回退两步式 meta meta。"""
    _stub_config(
        monkeypatch,
        {
            "datasources": {
                "mydb": {
                    "url": "oracle://scott:***@db.example.com:1521/orcl",
                    "encrypted_password": _encrypted(),
                }
            }
        },
    )

    with pytest.raises(SystemExit) as exc:
        cmd_import_schema(_import_args("mydb"))
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "oracle" in err
    for supported in ("duckdb", "mysql", "postgres", "trino"):
        assert supported in err
    assert "meta meta" in err


def test_import_schema_connection_failure_masks_password(
    monkeypatch, capsys, fake_key, tmp_path
):
    """分支 6：连接失败 → 一行式报错、展示 URL 脱敏、提示检查网络/账号、不抛堆栈。

    报错只带异常类型名 + 脱敏展示名，不携带异常原文（PR #32 评审风险 1/5：
    str(e) 可能内嵌未脱敏 URL）。
    """

    class RaisingLoader:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def close(self) -> None:
            pass

        @property
        def PhysicalTable(self) -> pd.DataFrame:
            raise pymysql.err.OperationalError(
                f"could not connect to mysql+pymysql://root:{PASSWORD}@db.example.com:3306/appdb"
            )

        @property
        def Col(self) -> pd.DataFrame:
            return _column_df()

    monkeypatch.setattr(meta_common, "MysqlLoader", RaisingLoader)
    _stub_config(
        monkeypatch,
        {
            "datasources": {
                "mydb": {"url": MYSQL_URL_MASKED, "encrypted_password": _encrypted()}
            }
        },
    )
    _stub_graph_ops(monkeypatch)

    with pytest.raises(SystemExit) as exc:
        cmd_import_schema(_import_args("mydb", output=str(tmp_path / "out")))
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "读取元数据失败" in err
    assert "网络" in err and "账号" in err
    assert "mysql+pymysql://root:***@db.example.com:3306/appdb" in err  # 脱敏展示名
    assert "OperationalError" in err  # 异常类型名保留（定位用）
    assert PASSWORD not in err
    assert "could not connect" not in err  # 异常原文不携带（可能含未脱敏 URL）
    assert "Traceback" not in err


def test_import_schema_internal_error_not_misreported_as_connection_failure(
    monkeypatch, capsys, fake_key, tmp_path
):
    """PR #32 评审风险 5：内部缺陷（KeyError 等）不误报成连接失败，保留异常
    类型名供定位，不携带异常原文。"""

    class BrokenLoader:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def close(self) -> None:
            pass

        @property
        def PhysicalTable(self) -> pd.DataFrame:
            return _table_df()

        @property
        def Col(self) -> pd.DataFrame:
            raise KeyError(f"orders-{PASSWORD}")

    monkeypatch.setattr(meta_common, "MysqlLoader", BrokenLoader)
    _stub_config(
        monkeypatch,
        {
            "datasources": {
                "mydb": {"url": MYSQL_URL_MASKED, "encrypted_password": _encrypted()}
            }
        },
    )
    _stub_graph_ops(monkeypatch)

    with pytest.raises(SystemExit) as exc:
        cmd_import_schema(_import_args("mydb", output=str(tmp_path / "out")))
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "内部错误" in err
    assert "KeyError" in err
    assert "网络" not in err  # 不误报成连接失败
    assert "orders" not in err  # 异常原文不携带
    assert PASSWORD not in err


# ---------------------------------------------------------------------------
# 凭据泄漏断言（stdout / stderr / 日志）
# ---------------------------------------------------------------------------


def test_no_plaintext_password_in_stdout_stderr_logs(
    loader_calls, fake_key, tmp_path, monkeypatch, capsys, caplog
):
    """全程输出（含日志）不含明文密码，也不含回填后的完整 URL。"""
    caplog.set_level(logging.DEBUG)
    _stub_config(
        monkeypatch,
        {
            "datasources": {
                "mydb": {"url": MYSQL_URL_MASKED, "encrypted_password": _encrypted()}
            }
        },
    )
    _stub_graph_ops(monkeypatch)

    cmd_import_schema(_import_args("mydb", output=str(tmp_path / "out")))

    captured = capsys.readouterr()
    log_text = "\n".join(record.getMessage() for record in caplog.records)
    for text in (captured.out, captured.err, log_text):
        assert PASSWORD not in text
        assert f"root:{PASSWORD}@db.example.com" not in text


# ---------------------------------------------------------------------------
# DuckDB 路径零回归
# ---------------------------------------------------------------------------


@pytest.fixture
def duck_db(tmp_path):
    """构造只含 main schema 的临时 DuckDB 文件。"""
    db_path = str(tmp_path / "t.duckdb")
    conn = duckdb.connect(db_path)
    conn.execute("CREATE TABLE a (x INTEGER, y VARCHAR)")
    conn.execute("CREATE TABLE b (x INTEGER)")
    conn.close()
    return db_path


def test_import_schema_duckdb_one_shot_zero_regression(
    duck_db, tmp_path, monkeypatch, capsys
):
    """DuckDB 一步式零回归：CSV 导出 + 图库更新 + assets + 校验报告。"""
    out, assets = tmp_path / "out", tmp_path / "assets"
    assets.mkdir()
    _stub_config(
        monkeypatch,
        {
            "graph": {
                "backend": "ladybug",
                "ladybug": {"db_path": str(assets / "ontology.lbdb")},
            },
            "datasources": {"mydb": {"url": f"duckdb://{duck_db}"}},
        },
    )

    cmd_import_schema(
        _import_args("mydb", schemas="main", output=str(out), assets_dir=str(assets))
    )

    assert (out / "PhysicalTable.csv").exists()
    assert (out / "import-report.json").exists()
    assert "✅ import-schema 完成！" in capsys.readouterr().out


def test_import_schema_duckdb_requires_schemas(duck_db, tmp_path, monkeypatch, capsys):
    """DuckDB 零回归：--schemas 为空仍报「需要指定 --schemas」。"""
    _stub_config(monkeypatch, {"datasources": {"mydb": {"url": f"duckdb://{duck_db}"}}})

    with pytest.raises(SystemExit) as exc:
        cmd_import_schema(_import_args("mydb", schemas=""))
    assert exc.value.code == 1
    assert "需要指定 --schemas" in capsys.readouterr().err


def test_import_schema_duckdb_empty_result_lists_importable_schemas(
    duck_db, tmp_path, monkeypatch, capsys
):
    """DuckDB 零回归：schema 写错时提示可导入 schema 列表。"""
    _stub_config(monkeypatch, {"datasources": {"mydb": {"url": f"duckdb://{duck_db}"}}})

    with pytest.raises(SystemExit) as exc:
        cmd_import_schema(
            _import_args("mydb", schemas="nope", output=str(tmp_path / "out"))
        )
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "未发现任何表" in err
    assert "可导入的 schema" in err
    assert "main(2 张表)" in err


# ---------------------------------------------------------------------------
# PR #32 评审修复回归（裸路径 / 白名单预检 / trino catalog 错误分支）
# ---------------------------------------------------------------------------


def test_import_schema_bare_duckdb_path_without_scheme(
    duck_db, tmp_path, monkeypatch, capsys
):
    """PR #32 评审风险 6：无 `://` 的裸路径（如 ./data/local.duckdb）按 DuckDB
    文件路径处理，不再报「URL scheme 不受支持」。"""
    _stub_config(monkeypatch, {"datasources": {"mydb": {"url": duck_db}}})  # 裸路径
    _stub_graph_ops(monkeypatch)

    cmd_import_schema(
        _import_args("mydb", schemas="main", output=str(tmp_path / "out"))
    )

    assert (tmp_path / "out" / "PhysicalTable.csv").exists()
    assert "✅ import-schema 完成！" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("masked_url", "scheme_form", "supported_forms"),
    [
        (
            "mysql+mysqldb://root:***@db.example.com:3306/appdb",
            "mysql+mysqldb",
            "mysql / mysql+pymysql",
        ),
        (
            "postgresql+psycopg2://pg:***@pg.example.com:5432/appdb",
            "postgresql+psycopg2",
            "postgres / postgres+psycopg / postgresql / postgresql+psycopg",
        ),
    ],
)
def test_import_schema_driver_suffix_whitelist_precheck(
    masked_url, scheme_form, supported_forms, monkeypatch, capsys, fake_key
):
    """PR #32 评审风险 4：分发归一接受任意 +driver，但 loader 白名单不收的写法
    （mysql+mysqldb / postgresql+psycopg2）在预检处报可读错误（受支持写法清单 +
    两步式回退），不落入「scheme 与 --source 不匹配」错分支；报错不含明文密码。"""
    _stub_config(
        monkeypatch,
        {
            "datasources": {
                "mydb": {"url": masked_url, "encrypted_password": _encrypted()}
            }
        },
    )

    with pytest.raises(SystemExit) as exc:
        cmd_import_schema(_import_args("mydb"))
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert scheme_form in err
    assert "支持写法" in err and supported_forms in err
    assert "meta meta" in err  # 两步式回退提示（FRD §5 口径）
    assert "不匹配" not in err  # 不落错分支
    assert PASSWORD not in err


def test_import_schema_trino_missing_catalog_masks_password(
    monkeypatch, capsys, fake_key
):
    """PR #32 评审补测 a/e：import-schema 侧 trino 缺 catalog 错误分支，
    报错不含明文密码、不抛堆栈。"""
    _stub_config(
        monkeypatch,
        {
            "datasources": {
                "mydb": {
                    "url": "trino+https://analyst:***@trino.example.com:8443",
                    "encrypted_password": _encrypted(),
                }
            }
        },
    )

    with pytest.raises(SystemExit) as exc:
        cmd_import_schema(_import_args("mydb"))
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "catalog" in err
    assert PASSWORD not in err
    assert "Traceback" not in err


# ---------------------------------------------------------------------------
# 既有旗标透传（PR #32 评审补测 d）
# ---------------------------------------------------------------------------


def test_import_schema_passes_mode_and_lock_flags_to_graph_pipeline(
    duck_db, tmp_path, monkeypatch
):
    """--mode 三取值 / --wait / --fail-fast 经 import-schema 原样透传给
    _update_graph 与 _write_import_report（FRD §2 既有旗标语义不变）。

    已知尖角（本期不修，见 progress.md「PR #32 评审修复记录」）：--mode clear
    在 import-schema 里同样直传 _update_graph（走重建分支），并不清空图库
    （清空走 `meta graph --mode clear`）；本例钉住当前透传行为。
    """
    calls: dict = {}
    state_sentinel = {
        "available": True,
        "queried_at": "2026-12-26T00:00:00+08:00",
        "nodes": {"PhysicalTable": 1},
        "edges": {},
        "reason": None,
    }

    def fake_update_graph(
        output, mode, *, lock_wait=None, lock_fail_fast=False, report_state=None
    ):
        calls["update"] = {
            "output": output,
            "mode": mode,
            "lock_wait": lock_wait,
            "lock_fail_fast": lock_fail_fast,
            "report_state": report_state,
        }
        # 模拟写图后回填实测图状态（真实实现由 _record_graph_state 完成）
        if report_state is not None:
            report_state["graph_state"] = state_sentinel
        return True

    def fake_write_report(output, mode, report, **kwargs):
        # 全部关键字入账：吞掉 graph_state 会让「接线丢失/改名」静默通过
        calls["report"] = {
            "output": output,
            "mode": mode,
            "report": report,
            **kwargs,
        }

    monkeypatch.setattr(meta_commands, "_update_graph", fake_update_graph)
    monkeypatch.setattr(meta_commands, "_generate_assets", lambda *a, **kw: None)
    monkeypatch.setattr(meta_commands, "_write_import_report", fake_write_report)
    _stub_config(monkeypatch, {"datasources": {"mydb": {"url": f"duckdb://{duck_db}"}}})

    for mode in ("update", "rebuild", "clear"):
        calls.clear()
        report = str(tmp_path / f"report-{mode}.json")
        cmd_import_schema(
            _import_args(
                "mydb",
                schemas="main",
                output=str(tmp_path / f"out-{mode}"),
                mode=mode,
                wait=90,
                fail_fast=True,
                report=report,
            )
        )
        assert calls["update"]["mode"] == mode
        assert calls["update"]["lock_wait"] == 90
        assert calls["update"]["lock_fail_fast"] is True
        assert calls["report"]["mode"] == mode
        assert calls["report"]["report"] == report
        # 回填的图状态经 import-schema 原样透传到报告写入（接线不丢）
        assert "graph_state" in calls["report"]
        assert calls["report"]["graph_state"] == state_sentinel
