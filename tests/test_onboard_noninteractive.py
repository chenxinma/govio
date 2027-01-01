"""onboard 非交互图后端配置测试（FRD: docs/tasks/X33-onboard-noninteractive/FRD.md §7）

TestTestDatasource 为 round10 P2 新增：--test-datasource 只测不落盘
（owner 决策 1：独立测试入口，不与 --add-datasource 保存语义组合）。
"""

import secrets
import sys
from pathlib import Path

import pytest

from govio.dbtest import ConnectionTestResult


class _ExplodingQuestionary:
    """任何 questionary 调用都视为失败（非交互路径不得弹交互）"""

    def __getattr__(self, name):
        raise AssertionError(f"非交互路径不应调用 questionary.{name}")


@pytest.fixture
def cm(monkeypatch, tmp_path):
    """隔离配置文件与加密，questionary 一律炸掉

    encrypt_value 双点位打桩：onboard 模块级引用（--password 独立存储路径）
    与 crypto 模块级引用（extract_and_encrypt 内部调用，URL 含密码路径）。
    """
    import govio.cli.onboard as onboard_module
    import govio.crypto as crypto_module
    from govio.cli.config import ConfigManager

    config_path = tmp_path / ".govio" / "config.yaml"
    monkeypatch.setattr(
        onboard_module, "ConfigManager", lambda: ConfigManager(config_path)
    )
    monkeypatch.setattr(onboard_module, "encrypt_value", lambda p: f"enc:{p}")
    monkeypatch.setattr(crypto_module, "encrypt_value", lambda p: f"enc:{p}")
    monkeypatch.setattr(onboard_module, "questionary", _ExplodingQuestionary())
    return ConfigManager(config_path)


@pytest.fixture
def cli(monkeypatch, tmp_path, cm):
    """通过 govio.cli.main.main() 走完整 CLI 路由（sys.argv + main 侧 ConfigManager）"""
    import importlib

    from govio.cli.config import ConfigManager

    # govio.cli.main 属性被 __init__ re-export 的 main 函数遮蔽，需从 sys.modules 取模块
    main_module = importlib.import_module("govio.cli.main")
    config_path = tmp_path / ".govio" / "config.yaml"
    monkeypatch.setattr(
        main_module, "ConfigManager", lambda: ConfigManager(config_path)
    )

    def run(*argv):
        monkeypatch.setattr(sys, "argv", ["govio-cli", *argv])
        main_module.main()

    return run


def _run_graph_cli(**kwargs):
    from govio.cli.onboard import onboard_graph_cli

    onboard_graph_cli(**kwargs)


class TestGraphCliDefaults:
    """FRD §7-1/2：缺省值与自定义路径"""

    def test_ladybug_default_db_path(self, cm):
        _run_graph_cli(backend="ladybug")

        saved = cm.load()
        assert saved["graph"] == {
            "backend": "ladybug",
            "ladybug": {"db_path": str(Path.home() / ".govio" / "ontology.lbdb")},
        }

    def test_ladybug_custom_db_path(self, cm, tmp_path):
        db = tmp_path / "custom.lbdb"
        _run_graph_cli(backend="ladybug", db_path=str(db))

        assert cm.load()["graph"]["ladybug"]["db_path"] == str(db)

    def test_falkordb_defaults(self, cm):
        _run_graph_cli(backend="falkordb")

        assert cm.load()["graph"] == {
            "backend": "falkordb",
            "falkordb": {"host": "localhost", "port": 6379, "graph": "ontology"},
        }

    def test_falkordb_custom(self, cm):
        _run_graph_cli(backend="falkordb", host="h", port="1234", graph_name="g")

        assert cm.load()["graph"] == {
            "backend": "falkordb",
            "falkordb": {"host": "h", "port": 1234, "graph": "g"},
        }


class TestGraphCliIdempotent:
    """FRD §7-3：graph 段 upsert 覆盖、datasources 保留不变"""

    def test_switch_backend_preserves_datasources(self, cm):
        from govio.cli.onboard import add_datasource

        _run_graph_cli(backend="ladybug")
        add_datasource("mydb", "duckdb:///x.db", config_manager=cm)

        _run_graph_cli(backend="falkordb", host="h", port="1234", graph_name="g")

        saved = cm.load()
        assert saved["graph"]["backend"] == "falkordb"
        assert saved["graph"]["falkordb"] == {"host": "h", "port": 1234, "graph": "g"}
        assert saved["datasources"]["mydb"]["url"] == "duckdb:///x.db"

    def test_repeat_same_backend_idempotent(self, cm):
        _run_graph_cli(backend="ladybug")
        first = cm.load()
        _run_graph_cli(backend="ladybug")
        assert cm.load() == first


class TestGraphCliWithDatasource:
    """FRD §7-4：图后端 + 数据源增删组合，单次落盘"""

    def test_combined_add(self, cm, tmp_path):
        db = tmp_path / "x.lbdb"
        _run_graph_cli(
            backend="ladybug",
            db_path=str(db),
            add_name="mydb",
            url="duckdb:///x.db",
        )

        saved = cm.load()
        assert saved["graph"]["ladybug"]["db_path"] == str(db)
        assert saved["datasources"]["mydb"]["url"] == "duckdb:///x.db"
        assert saved["datasources"]["mydb"]["connect_args"] == {}

    def test_combined_add_password_encrypted_and_masked(self, cm):
        _run_graph_cli(
            backend="ladybug",
            add_name="pg",
            url="postgresql://user:pw@host:5432/db",
        )

        entry = cm.load()["datasources"]["pg"]
        assert entry["url"] == "postgresql://user:***@host:5432/db"
        assert entry["encrypted_password"] == "enc:pw"

    def test_combined_add_duplicate_then_overwrite(self, cm):
        _run_graph_cli(backend="ladybug", add_name="mydb", url="duckdb:///a.db")

        with pytest.raises(SystemExit) as excinfo:
            _run_graph_cli(backend="ladybug", add_name="mydb", url="duckdb:///b.db")
        assert excinfo.value.code == 1

        _run_graph_cli(
            backend="ladybug", add_name="mydb", url="duckdb:///b.db", overwrite=True
        )
        assert cm.load()["datasources"]["mydb"]["url"] == "duckdb:///b.db"

    def test_combined_remove(self, cm):
        from govio.cli.onboard import add_datasource

        add_datasource("a", "duckdb:///a.duckdb", config_manager=cm)
        _run_graph_cli(backend="ladybug", remove_name="a")

        saved = cm.load()
        assert saved["graph"]["backend"] == "ladybug"
        assert "datasources" not in saved


class TestGraphCliErrors:
    """FRD §7-5：错误路径均 exit 1 且 stderr 含 错误:"""

    def _assert_fail(self, capsys, match):
        err = capsys.readouterr().err
        assert "错误:" in err
        assert match in err

    def test_falkordb_port_not_digit(self, cm, capsys):
        with pytest.raises(SystemExit) as excinfo:
            _run_graph_cli(backend="falkordb", port="abc")
        assert excinfo.value.code == 1
        self._assert_fail(capsys, "端口必须是数字")

    def test_mismatched_backend_flag(self, cm, capsys):
        with pytest.raises(SystemExit) as excinfo:
            _run_graph_cli(backend="ladybug", host="x")
        assert excinfo.value.code == 1
        self._assert_fail(capsys, "--host 需配合 --backend falkordb")

    def test_add_without_url(self, cm, capsys):
        with pytest.raises(SystemExit) as excinfo:
            _run_graph_cli(backend="ladybug", add_name="mydb")
        assert excinfo.value.code == 1
        self._assert_fail(capsys, "--url")

    def test_add_and_remove_conflict(self, cm, capsys):
        with pytest.raises(SystemExit) as excinfo:
            _run_graph_cli(
                backend="ladybug",
                add_name="a",
                url="duckdb:///a.db",
                remove_name="b",
            )
        assert excinfo.value.code == 1
        self._assert_fail(capsys, "不能同时使用")

    def test_remove_with_url_rejected(self, cm, capsys):
        with pytest.raises(SystemExit) as excinfo:
            _run_graph_cli(backend="ladybug", remove_name="a", url="duckdb:///a.db")
        assert excinfo.value.code == 1
        self._assert_fail(capsys, "--remove-datasource 不接受")

    def test_no_error_leaves_config_untouched(self, cm, capsys):
        """报错退出不落盘（校验先行）"""
        with pytest.raises(SystemExit):
            _run_graph_cli(backend="falkordb", port="abc")
        assert not cm.exists()


class TestCliRouting:
    """FRD §3.2/§7-6/7：路由与向后兼容"""

    def test_backend_flag_routes_non_interactive(self, cli, cm, tmp_path):
        cli("onboard", "--backend", "ladybug", "--db-path", str(tmp_path / "a.lbdb"))

        saved = cm.load()
        assert saved["graph"]["backend"] == "ladybug"
        assert saved["graph"]["ladybug"]["db_path"] == str(tmp_path / "a.lbdb")

    def test_graph_flag_without_backend_fails(self, cli, cm, capsys):
        with pytest.raises(SystemExit) as excinfo:
            cli("onboard", "--db-path", "x.lbdb")
        assert excinfo.value.code == 1
        assert "--db-path 需配合 --backend ladybug" in capsys.readouterr().err

    def test_combined_via_cli(self, cli, cm):
        cli(
            "onboard",
            "--backend",
            "ladybug",
            "--add-datasource",
            "mydb",
            "--url",
            "duckdb:///x.db",
        )

        saved = cm.load()
        assert saved["graph"]["backend"] == "ladybug"
        assert saved["datasources"]["mydb"]["url"] == "duckdb:///x.db"

    def test_datasource_flags_keep_existing_route(self, cli, cm, monkeypatch):
        """不带 --backend 的数据源旗标仍走 onboard_datasource_cli（零回归）"""
        import govio.cli.onboard as onboard_module

        called = {}
        monkeypatch.setattr(
            onboard_module,
            "onboard_datasource_cli",
            lambda **kw: called.setdefault("kw", kw),
        )
        cli("onboard", "--add-datasource", "a", "--url", "duckdb:///a.db")
        assert called["kw"]["add_name"] == "a"

    def test_bare_onboard_still_interactive(self, cli, monkeypatch):
        """不带 --backend 且无数据源旗标时仍走交互向导"""
        import govio.cli.onboard as onboard_module

        called = []
        monkeypatch.setattr(onboard_module, "onboard", lambda: called.append(1))
        cli("onboard")
        assert called == [1]

    def test_url_without_add_datasource_keeps_error(self, cli, capsys):
        with pytest.raises(SystemExit) as excinfo:
            cli("onboard", "--url", "duckdb:///a.db")
        assert excinfo.value.code == 1
        assert "需配合 --add-datasource" in capsys.readouterr().err

    def test_help_lists_new_flags(self, cli, capsys):
        with pytest.raises(SystemExit) as excinfo:
            cli("onboard", "--help")
        assert excinfo.value.code == 0
        out = capsys.readouterr().out
        for flag in (
            "--backend",
            "--db-path",
            "--host",
            "--port",
            "--graph",
            "--test-datasource",
        ):
            assert flag in out


def _run_test_cli(**kwargs):
    from govio.cli.onboard import onboard_test_datasource_cli

    onboard_test_datasource_cli(**kwargs)


def _stub_connection(monkeypatch, result: ConnectionTestResult) -> list[dict]:
    """打桩 onboard 模块级 test_connection 引用，记录入参并返回固定结果。"""
    import govio.cli.onboard as onboard_module

    calls: list[dict] = []

    def _fake(url, password=None, connect_args=None, timeout=10):
        calls.append({"url": url, "password": password, "connect_args": connect_args})
        return result

    monkeypatch.setattr(onboard_module, "test_connection", _fake)
    return calls


class TestTestDatasource:
    """onboard --test-datasource：只测不落盘（round10 P2）"""

    def test_success_prints_checkmark_exit_zero(self, cm, capsys, monkeypatch):
        calls = _stub_connection(
            monkeypatch,
            ConnectionTestResult(
                True, "连接成功: mysql+pymysql://u:***@h/db（SELECT 1 通过）"
            ),
        )
        _run_test_cli(url="mysql+pymysql://u:p@h/db")  # 正常返回 = 退出 0
        out = capsys.readouterr().out
        assert "✅" in out
        assert "SELECT 1 通过" in out
        assert calls[0]["url"] == "mysql+pymysql://u:p@h/db"

    def test_failure_prints_cross_exit_nonzero(self, cm, capsys, monkeypatch):
        _stub_connection(
            monkeypatch,
            ConnectionTestResult(
                False, "连不上: Access denied（URL: mysql+pymysql://u:***@h/db）"
            ),
        )
        with pytest.raises(SystemExit) as excinfo:
            _run_test_cli(url="mysql+pymysql://u:p@h/db")
        assert excinfo.value.code == 1
        err = capsys.readouterr().err
        assert "❌" in err
        assert "连不上" in err

    @pytest.mark.parametrize(
        ("kwargs", "expected_flag"),
        [
            ({"backend": "ladybug"}, "--backend"),
            ({"db_path": "x.lbdb"}, "--db-path"),
            ({"host": "h"}, "--host"),
            ({"port": "6379"}, "--port"),
            ({"graph_name": "g"}, "--graph"),
            ({"add_name": "a"}, "--add-datasource"),
            ({"remove_name": "a"}, "--remove-datasource"),
            ({"overwrite": True}, "--overwrite"),
        ],
    )
    def test_conflicting_flags_rejected(self, cm, capsys, kwargs, expected_flag):
        """旗标校验矩阵：与一切读写旗标互斥（只测不落盘）。"""
        with pytest.raises(SystemExit) as excinfo:
            _run_test_cli(url="duckdb:///x.db", **kwargs)
        assert excinfo.value.code == 1
        err = capsys.readouterr().err
        assert "--test-datasource 不能与" in err
        assert expected_flag in err
        assert "只测不落盘" in err

    def test_missing_url_rejected(self, cm, capsys):
        with pytest.raises(SystemExit) as excinfo:
            _run_test_cli()
        assert excinfo.value.code == 1
        assert "--test-datasource 需同时提供 --url" in capsys.readouterr().err

    def test_password_conflict_with_url_embedded_password(self, cm, capsys):
        """与 _apply_add_datasource 同款校验：URL 已含密码时拒绝 --password。"""
        with pytest.raises(SystemExit) as excinfo:
            _run_test_cli(url="mysql+pymysql://u:p@h/db", password="x")
        assert excinfo.value.code == 1
        assert "已包含密码" in capsys.readouterr().err

    def test_password_without_userinfo_rejected(self, cm, capsys):
        """userinfo 校验与 _apply_add_datasource 同口径（PR #40 评审 minor 2）：
        无 username 的 URL 拒绝 --password（URL.set 回填后 str/render 静默丢密码）。"""
        with pytest.raises(SystemExit) as excinfo:
            _run_test_cli(url="mysql+pymysql://h:3306/db", password="x")
        assert excinfo.value.code == 1
        assert "URL 不含用户信息(@)" in capsys.readouterr().err

    def test_password_with_invalid_url_rejected_readable(self, cm, capsys):
        """--password + 非法 URL：make_url 失败转可读报错退出，不抛堆栈。"""
        with pytest.raises(SystemExit) as excinfo:
            _run_test_cli(url="mysql+pymysql://u@:bad:port/db", password="x")
        assert excinfo.value.code == 1
        err = capsys.readouterr().err
        assert "URL 格式无效" in err
        assert "Traceback" not in err

    @pytest.mark.parametrize(
        "url",
        [
            "mysql+pymysql://u:p@h/db",
            "mysql+pymysql://h:3306/db",
            "mysql+pymysql://u@:bad:port/db",
        ],
    )
    def test_password_preflight_error_matches_add_datasource(self, cm, capsys, url):
        """密码预检 characterization：两个非交互入口的脱敏错误文案完全一致。"""
        from govio.cli.onboard import _apply_add_datasource

        with pytest.raises(ValueError) as exc_info:
            _apply_add_datasource({}, "ds", url, password="x")
        expected = str(exc_info.value)

        with pytest.raises(SystemExit) as exit_info:
            _run_test_cli(url=url, password="x")
        assert exit_info.value.code == 1
        assert capsys.readouterr().err.strip() == f"错误: {expected}"
        assert not cm.exists()

    def test_password_forwarded_to_test_connection(self, cm, monkeypatch):
        calls = _stub_connection(monkeypatch, ConnectionTestResult(True, "ok"))
        _run_test_cli(url="mysql+pymysql://u@h/db", password="pw")
        assert calls[0]["password"] == "pw"

    def test_connect_args_parsed_and_forwarded(self, cm, monkeypatch):
        calls = _stub_connection(monkeypatch, ConnectionTestResult(True, "ok"))
        _run_test_cli(
            url="mysql+pymysql://u@h/db",
            connect_args=["charset=utf8mb4", "timeout=30"],
        )
        assert calls[0]["connect_args"] == {"charset": "utf8mb4", "timeout": 30}

    def test_invalid_connect_args_rejected(self, cm, capsys):
        with pytest.raises(SystemExit) as excinfo:
            _run_test_cli(url="mysql+pymysql://u@h/db", connect_args=["bad"])
        assert excinfo.value.code == 1
        assert "连接参数格式错误" in capsys.readouterr().err

    def test_config_byte_identical_after_success_and_failure(
        self, cli, cm, monkeypatch, tmp_path
    ):
        """全程 config.yaml 零写入：既有配置逐字节不变（成功/失败两路径）。"""
        cm.save(
            {
                "graph": {
                    "backend": "ladybug",
                    "ladybug": {"db_path": str(tmp_path / "a.lbdb")},
                },
                "datasources": {"mydb": {"url": "duckdb:///x.db", "connect_args": {}}},
            }
        )
        before = cm.config_path.read_bytes()

        _stub_connection(monkeypatch, ConnectionTestResult(True, "ok"))
        cli("onboard", "--test-datasource", "--url", "mysql+pymysql://u:p@h/db")
        assert cm.config_path.read_bytes() == before

        _stub_connection(monkeypatch, ConnectionTestResult(False, "连不上: x"))
        with pytest.raises(SystemExit):
            cli("onboard", "--test-datasource", "--url", "mysql+pymysql://u:p@h/db")
        assert cm.config_path.read_bytes() == before

    def test_no_config_created(self, cli, cm, monkeypatch):
        """无配置文件时测试也不创建（只测不落盘）。"""
        _stub_connection(monkeypatch, ConnectionTestResult(True, "ok"))
        cli("onboard", "--test-datasource", "--url", "duckdb:///x.db")
        assert not cm.exists()

    def test_cli_routes_test_datasource_with_password(
        self, cli, cm, capsys, monkeypatch
    ):
        """main.py 装配：--test-datasource 优先路由，--password 透传，不弹交互。"""
        calls = _stub_connection(monkeypatch, ConnectionTestResult(True, "连接成功"))
        cli(
            "onboard",
            "--test-datasource",
            "--url",
            "mysql+pymysql://u@h/db",
            "--password",
            "pw",
        )
        assert calls[0]["url"] == "mysql+pymysql://u@h/db"
        assert calls[0]["password"] == "pw"
        assert calls[0]["connect_args"] == {}
        assert "✅" in capsys.readouterr().out

    def test_cli_conflict_with_add_datasource(self, cli, cm, capsys):
        with pytest.raises(SystemExit) as excinfo:
            cli(
                "onboard",
                "--test-datasource",
                "--add-datasource",
                "a",
                "--url",
                "duckdb:///x.db",
            )
        assert excinfo.value.code == 1
        assert "不能与" in capsys.readouterr().err

    def test_cli_failure_output_masks_password(self, cli, cm, capsys, monkeypatch):
        """不打桩 test_connection：驱动报错内嵌明文密码，CLI 输出全程脱敏。

        密码运行期生成并 f-string 拼入模拟报错与 URL（GitGuardian：不落明文
        字面量，PR #40 owner 评审 blocker 处置）。
        """
        secret = f"sec-{secrets.token_urlsafe(9)}"

        def _fake_create_engine(url, connect_args=None):
            raise RuntimeError(
                '(pymysql.err.OperationalError) (1045, "Access denied for user '
                f"'root'@'h' (using password: {secret})\")"
            )

        monkeypatch.setattr("sqlalchemy.create_engine", _fake_create_engine)
        with pytest.raises(SystemExit) as excinfo:
            cli(
                "onboard",
                "--test-datasource",
                "--url",
                f"mysql+pymysql://root:{secret}@h:3306/db",
            )
        assert excinfo.value.code == 1
        captured = capsys.readouterr()
        combined = captured.out + captured.err
        assert secret not in combined
        assert "***" in combined
        assert "❌" in captured.err

    def test_cli_duckdb_real_file_success(self, cli, cm, tmp_path, capsys):
        """不打桩：真实本地 duckdb 文件端到端 ✅ 退出 0。"""
        import duckdb

        db = tmp_path / "x.duckdb"
        conn = duckdb.connect(str(db))
        conn.execute("CREATE TABLE t(x INTEGER)")
        conn.close()
        cli("onboard", "--test-datasource", "--url", f"duckdb://{db}")
        assert "✅" in capsys.readouterr().out

    def test_cli_duckdb_missing_path_fails(self, cli, cm, tmp_path, capsys):
        """不打桩：duckdb 路径不存在 → ❌ 可读报错退出非零。"""
        with pytest.raises(SystemExit) as excinfo:
            cli(
                "onboard",
                "--test-datasource",
                "--url",
                f"duckdb://{tmp_path / 'nope.duckdb'}",
            )
        assert excinfo.value.code == 1
        err = capsys.readouterr().err
        assert "❌" in err
        assert "路径不存在" in err
