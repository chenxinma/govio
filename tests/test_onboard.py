import secrets
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from govio.dbtest import ConnectionTestResult


def create_test_csv_files(csv_dir: Path):
    """创建测试用的 CSV 文件"""
    csv_dir.mkdir(parents=True, exist_ok=True)

    (csv_dir / "PhysicalTable.csv").write_text(
        """:ID(PhysicalTable),name,full_table_name
table1,表1,SCHEMA.TABLE1
""",
        encoding="utf-8",
    )

    (csv_dir / "Col.csv").write_text(
        """:ID(Col),name,column_name,full_table_name
col1,字段1,COL1,SCHEMA.TABLE1
""",
        encoding="utf-8",
    )

    (csv_dir / "Datasource.csv").write_text(
        """:ID(Datasource),datasource_name,name,source_type,filter
ds1,DS1,数据源1,mysql,{}
""",
        encoding="utf-8",
    )

    (csv_dir / "Standard.csv").write_text(
        """:ID(Standard),name
std1,标准1
""",
        encoding="utf-8",
    )

    (csv_dir / "HAS_COLUMN.csv").write_text(
        """:START_ID(PhysicalTable),:END_ID(Col)
table1,col1
""",
        encoding="utf-8",
    )

    (csv_dir / "OWNS.csv").write_text(
        """:START_ID(Datasource),:END_ID(PhysicalTable)
ds1,table1
""",
        encoding="utf-8",
    )


def test_validate_csv_directory():
    from govio.cli.onboard import validate_csv_directory

    with tempfile.TemporaryDirectory() as tmpdir:
        csv_dir = Path(tmpdir) / "csv"
        csv_dir.mkdir()

        (csv_dir / "PhysicalTable.csv").write_text(
            ":ID(PhysicalTable),name\n", encoding="utf-8"
        )

        assert validate_csv_directory(csv_dir) is True

        empty_dir = Path(tmpdir) / "empty"
        empty_dir.mkdir()

        assert validate_csv_directory(empty_dir) is False


def test_onboard_ladybug_workflow(monkeypatch, tmp_path):
    import importlib

    from govio.cli.config import ConfigManager

    onboard_module = importlib.import_module("govio.cli.onboard")

    config_path = tmp_path / ".govio" / "config.yaml"

    def mock_config_manager():
        return ConfigManager(config_path)

    monkeypatch.setattr(onboard_module, "ConfigManager", mock_config_manager)

    db_path = tmp_path / "ontology.lbdb"

    with patch.object(onboard_module, "questionary") as mock_q:
        # select backend -> ladybug
        mock_q.select.return_value.ask.return_value = "ladybug"
        mock_q.Choice = MagicMock(side_effect=lambda label, value: (label, value))
        # text for db path
        mock_q.text.return_value.ask.return_value = str(db_path)
        # prompt_datasource_config -> None (skip)
        monkeypatch.setattr(
            onboard_module, "prompt_datasource_config", lambda *a, **kw: None
        )

        onboard_module.onboard()

    assert config_path.exists()

    saved_config = ConfigManager(config_path).load()
    assert saved_config["graph"]["backend"] == "ladybug"
    assert saved_config["graph"]["ladybug"]["db_path"] == str(db_path)


def test_onboard_falkordb_workflow(monkeypatch, tmp_path):
    import importlib

    from govio.cli.config import ConfigManager

    onboard_module = importlib.import_module("govio.cli.onboard")

    config_path = tmp_path / ".govio" / "config.yaml"

    def mock_config_manager():
        return ConfigManager(config_path)

    monkeypatch.setattr(onboard_module, "ConfigManager", mock_config_manager)

    with patch.object(onboard_module, "questionary") as mock_q:
        # select backend -> falkordb
        mock_q.select.return_value.ask.return_value = "falkordb"
        mock_q.Choice = MagicMock(side_effect=lambda label, value: (label, value))
        # text inputs: host, port, graph_name
        mock_q.text.return_value.ask.side_effect = ["localhost", "6379", "test_graph"]
        # prompt_datasource_config -> None (skip)
        monkeypatch.setattr(
            onboard_module, "prompt_datasource_config", lambda *a, **kw: None
        )

        onboard_module.onboard()

    saved_config = ConfigManager(config_path).load()
    assert saved_config["graph"]["backend"] == "falkordb"
    assert saved_config["graph"]["falkordb"]["host"] == "localhost"
    assert saved_config["graph"]["falkordb"]["port"] == 6379
    assert saved_config["graph"]["falkordb"]["graph"] == "test_graph"


def test_onboard_skip_backend_when_existing(monkeypatch, tmp_path):
    """测试已有配置时跳过图后端配置，仅配置数据源"""
    import importlib

    from govio.cli.config import ConfigManager

    onboard_module = importlib.import_module("govio.cli.onboard")

    config_path = tmp_path / ".govio" / "config.yaml"

    # 预先创建已有配置
    existing_config = {
        "graph": {"backend": "ladybug", "ladybug": {"db_path": "/tmp/test.lbdb"}},
    }
    ConfigManager(config_path).save(existing_config)

    def mock_config_manager():
        return ConfigManager(config_path)

    monkeypatch.setattr(onboard_module, "ConfigManager", mock_config_manager)

    with patch.object(onboard_module, "questionary") as mock_q:
        # confirm: skip backend, only datasource
        mock_q.confirm.return_value.ask.return_value = True
        # prompt_datasource_config -> None (skip)
        monkeypatch.setattr(
            onboard_module, "prompt_datasource_config", lambda *a, **kw: None
        )

        onboard_module.onboard()

    saved_config = ConfigManager(config_path).load()
    assert saved_config["graph"]["backend"] == "ladybug"


class TestPromptConnectArgs:
    """测试 prompt_connect_args 函数"""

    def test_empty_input(self):
        """测试空输入返回空字典"""
        from govio.cli.onboard import prompt_connect_args

        with patch("govio.cli.onboard.questionary") as mock_q:
            mock_q.text.return_value.ask.return_value = ""
            result = prompt_connect_args()
            assert result == {}

    def test_single_kv(self):
        """测试单个 key-value 输入"""
        from govio.cli.onboard import prompt_connect_args

        with patch("govio.cli.onboard.questionary") as mock_q:
            mock_q.text.return_value.ask.side_effect = ["ssl=true", ""]
            result = prompt_connect_args()
            assert result == {"ssl": True}

    def test_multiple_kv(self):
        """测试多个 key-value 输入"""
        from govio.cli.onboard import prompt_connect_args

        with patch("govio.cli.onboard.questionary") as mock_q:
            mock_q.text.return_value.ask.side_effect = [
                "ssl=true",
                "timeout=30",
                "name=test",
                "",
            ]
            result = prompt_connect_args()
            assert result == {"ssl": True, "timeout": 30, "name": "test"}

    def test_invalid_format_then_valid(self):
        """测试格式错误后继续输入"""
        from govio.cli.onboard import prompt_connect_args

        with patch("govio.cli.onboard.questionary") as mock_q:
            mock_q.text.return_value.ask.side_effect = ["invalid", "key=value", ""]
            result = prompt_connect_args()
            assert result == {"key": "value"}

    def test_keep_existing(self):
        """测试保留已有参数"""
        from govio.cli.onboard import prompt_connect_args

        existing = {"ssl": True, "timeout": 30}
        with patch("govio.cli.onboard.questionary") as mock_q:
            mock_q.confirm.return_value.ask.return_value = True
            result = prompt_connect_args(existing)
            assert result == existing

    def test_replace_existing(self):
        """测试替换已有参数"""
        from govio.cli.onboard import prompt_connect_args

        existing = {"ssl": True}
        with patch("govio.cli.onboard.questionary") as mock_q:
            mock_q.confirm.return_value.ask.return_value = False
            mock_q.text.return_value.ask.side_effect = ["timeout=60", ""]
            result = prompt_connect_args(existing)
            assert result == {"timeout": 60}

    def test_float_value(self):
        """测试浮点数值"""
        from govio.cli.onboard import prompt_connect_args

        with patch("govio.cli.onboard.questionary") as mock_q:
            mock_q.text.return_value.ask.side_effect = ["ratio=0.5", ""]
            result = prompt_connect_args()
            assert result == {"ratio": 0.5}


class TestCliDatasource:
    """测试非交互式数据源管理（onboard --add-datasource 等）"""

    @pytest.fixture
    def cm(self, monkeypatch, tmp_path):
        """隔离配置文件与加密密钥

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
        return ConfigManager(config_path)

    def test_add_datasource_basic(self, cm):
        """添加含密码 URL 的数据源，密码脱敏加密存储"""
        from govio.cli.onboard import add_datasource

        entry = add_datasource(
            "prod",
            "mysql+pymysql://user:pw@host:3306/db",
            connect_args={"charset": "utf8mb4"},
        )
        assert entry["url"] == "mysql+pymysql://user:***@host:3306/db"
        assert entry["encrypted_password"] == "enc:pw"
        assert entry["connect_args"] == {"charset": "utf8mb4"}

        saved = cm.load()
        assert (
            saved["datasources"]["prod"]["url"]
            == "mysql+pymysql://user:***@host:3306/db"
        )

    def test_add_datasource_keeps_existing_graph(self, cm):
        """已有图后端配置时添加数据源不会破坏原配置"""
        from govio.cli.onboard import add_datasource

        cm.save(
            {"graph": {"backend": "ladybug", "ladybug": {"db_path": "/tmp/x.lbdb"}}}
        )
        add_datasource("ds1", "duckdb:///tmp/data.duckdb")

        saved = cm.load()
        assert saved["graph"]["backend"] == "ladybug"
        assert saved["datasources"]["ds1"]["url"] == "duckdb:///tmp/data.duckdb"
        assert saved["datasources"]["ds1"]["connect_args"] == {}

    def test_add_datasource_password_separate(self, cm):
        """--password 单独提供时不拼接 URL，独立加密存储（round10 P1）

        旧 _attach_password 把密码直接拼进 URL（特殊字符不编码，真 bug）；
        现 URL 原样落盘（无密码位），密码独立存 encrypted_password，建连时
        由 crypto.resolve_credential 经 URL.set(password=...) 回填。
        """
        from govio.cli.onboard import add_datasource

        entry = add_datasource(
            "pg", "postgresql://user@host:5432/db", password="s3cret"
        )
        assert entry["url"] == "postgresql://user@host:5432/db"
        assert entry["encrypted_password"] == "enc:s3cret"

        saved = cm.load()
        assert saved["datasources"]["pg"]["url"] == "postgresql://user@host:5432/db"
        assert saved["datasources"]["pg"]["encrypted_password"] == "enc:s3cret"

    def test_add_datasource_password_conflict(self, cm):
        """URL 已含密码时再传 password 报错"""
        from govio.cli.onboard import add_datasource

        with pytest.raises(ValueError, match="URL 中已包含密码"):
            add_datasource("pg", "postgresql://user:pw@host/db", password="other")

    def test_add_datasource_password_without_userinfo_rejected(self, cm):
        """PR #39 评审 Finding 1：--password + 无用户信息 URL → 报错且不落盘。

        旧 _attach_password 有此校验；P1 一度丢失，导致无 username 的 URL
        （如 mysql+pymysql://h:3306/db）静默落盘——URL.set(password=...) 回填后
        str/render 静默丢密码（SQLAlchemy 行为，owner 实测），建连成难解认证
        失败。文案沿旧口径（URL 不含用户信息(@)…）。
        """
        from govio.cli.onboard import add_datasource

        with pytest.raises(ValueError, match="URL 不含用户信息"):
            add_datasource("mydb", "mysql+pymysql://h:3306/db", password="pw")
        assert not cm.exists()  # 报错不落盘

        # 空用户名 @ 形态（make_url username=''）同样拒绝
        with pytest.raises(ValueError, match="URL 不含用户信息"):
            add_datasource("mydb", "mysql+pymysql://@h:3306/db", password="pw")
        assert not cm.exists()

    def test_add_datasource_password_malformed_url_readable_error(self, cm):
        """PR #39 评审 Finding 1：--password + make_url 无法解析的 URL →
        可读 ValueError，不抛堆栈（from None 断链）。"""
        from govio.cli.onboard import add_datasource

        with pytest.raises(ValueError) as exc_info:
            add_datasource("mydb", "mysql+pymysql://u@h:notaport/db", password="pw")
        assert "URL 格式无效" in str(exc_info.value)
        assert exc_info.value.__cause__ is None
        assert not cm.exists()

    def test_add_datasource_password_empty_username_message_masked(self, cm):
        """PR #39 评审 Finding 1 兜底：正则预检失配形态（空用户名带密码，如
        mysql://:pw@h）拒绝时经 mask_password（打码键取 make_url 解析结果）
        脱敏，明文不泄漏。"""
        import secrets

        from govio.cli.onboard import add_datasource

        secret = secrets.token_urlsafe(8)
        with pytest.raises(ValueError) as exc_info:
            add_datasource(
                "mydb", f"mysql+pymysql://:{secret}@h:3306/db", password="pw"
            )
        msg = str(exc_info.value)
        assert "URL 不含用户信息" in msg
        assert secret not in msg
        assert "***" in msg

    def test_add_datasource_invalid_url(self, cm):
        """缺少协议前缀的 URL 报错"""
        from govio.cli.onboard import add_datasource

        with pytest.raises(ValueError, match="URL 格式无效"):
            add_datasource("bad", "host:3306/db")

    def test_add_datasource_duplicate_requires_overwrite(self, cm):
        """同名数据源默认拒绝，--overwrite 才覆盖"""
        from govio.cli.onboard import add_datasource

        add_datasource("prod", "mysql+pymysql://u:p1@h1/db")
        with pytest.raises(ValueError, match="已存在"):
            add_datasource("prod", "mysql+pymysql://u:p2@h2/db")

        add_datasource("prod", "mysql+pymysql://u:p2@h2/db", overwrite=True)
        assert cm.load()["datasources"]["prod"]["url"] == "mysql+pymysql://u:***@h2/db"

    def test_remove_datasource(self, cm):
        """删除数据源，最后一个删除后移除 datasources 键"""
        from govio.cli.onboard import add_datasource, remove_datasource

        add_datasource("a", "duckdb:///a.duckdb")
        add_datasource("b", "duckdb:///b.duckdb")
        remove_datasource("a")
        assert "a" not in cm.load()["datasources"]

        remove_datasource("b")
        assert "datasources" not in cm.load()

        with pytest.raises(ValueError, match="不存在"):
            remove_datasource("a")

    def test_parse_cli_connect_args(self):
        """命令行连接参数解析与类型转换"""
        from govio.cli.onboard import parse_cli_connect_args

        result = parse_cli_connect_args(
            ["ssl=true", "timeout=30", "ratio=0.5", "name=x"]
        )
        assert result == {"ssl": True, "timeout": 30, "ratio": 0.5, "name": "x"}

        assert parse_cli_connect_args(None) == {}

        with pytest.raises(ValueError, match="格式错误"):
            parse_cli_connect_args(["invalid"])
        with pytest.raises(ValueError, match="格式错误"):
            parse_cli_connect_args(["=value"])

    def test_cli_add_datasource_end_to_end(self, cm, capsys):
        """CLI 入口：无配置文件时自动创建并提示图后端未配置"""
        from govio.cli.onboard import onboard_datasource_cli

        onboard_datasource_cli(
            add_name="prod",
            url="mysql+pymysql://user:pw@host:3306/db",
            connect_args=["charset=utf8mb4"],
        )
        saved = cm.load()
        assert saved["datasources"]["prod"]["encrypted_password"] == "enc:pw"
        out = capsys.readouterr().out
        assert "已添加数据源: prod" in out
        assert "尚未配置图后端" in out

    def test_cli_add_without_url_exits(self, cm, capsys):
        """CLI 入口：--add-datasource 缺少 --url 时退出码 1"""
        from govio.cli.onboard import onboard_datasource_cli

        with pytest.raises(SystemExit) as excinfo:
            onboard_datasource_cli(add_name="prod")
        assert excinfo.value.code == 1
        assert "--url" in capsys.readouterr().err

    def test_cli_add_and_remove_conflict_exits(self, cm):
        """CLI 入口：添加与删除互斥"""
        from govio.cli.onboard import onboard_datasource_cli

        with pytest.raises(SystemExit) as excinfo:
            onboard_datasource_cli(add_name="a", remove_name="b")
        assert excinfo.value.code == 1

    def test_cli_overwrite_duplicate_exits_without_flag(self, cm):
        """CLI 入口：同名未加 --overwrite 时退出码 1"""
        from govio.cli.onboard import onboard_datasource_cli

        onboard_datasource_cli(add_name="prod", url="duckdb:///a.duckdb")
        with pytest.raises(SystemExit) as excinfo:
            onboard_datasource_cli(add_name="prod", url="duckdb:///b.duckdb")
        assert excinfo.value.code == 1

        onboard_datasource_cli(
            add_name="prod", url="duckdb:///b.duckdb", overwrite=True
        )
        assert cm.load()["datasources"]["prod"]["url"] == "duckdb:///b.duckdb"


class TestPasswordRoundTrip:
    """round10 P1 验收：特殊字符密码经 onboard --password → 落盘 → 建连往返无损。

    覆盖 _attach_password 编码 bug 修复：密码含 @ : / # % 或非 ASCII 时，旧实现
    直接拼进 URL 产出坏 URL；新实现独立加密存储，建连时经 URL.set(password=...)
    回填（percent-encoding 由 SQLAlchemy 处理）。真实 Fernet 密钥落 tmp
    （不触碰 ~/.govio/.key），测试密码运行期生成（GitGuardian：不落明文字面量）。
    """

    @pytest.fixture
    def real_key_cm(self, monkeypatch, tmp_path):
        """真实加密密钥 + 隔离配置文件（不打桩 encrypt_value，走真 Fernet）。"""
        import govio.cli.onboard as onboard_module
        import govio.crypto as crypto_module
        from govio.cli.config import ConfigManager

        monkeypatch.setattr(crypto_module, "DEFAULT_KEY_PATH", tmp_path / ".key")
        config_path = tmp_path / ".govio" / "config.yaml"
        monkeypatch.setattr(
            onboard_module, "ConfigManager", lambda: ConfigManager(config_path)
        )
        return ConfigManager(config_path)

    @pytest.mark.parametrize(
        "password_factory",
        [
            lambda b: f"{b}@{b}",
            lambda b: f"{b}:{b}",
            lambda b: f"{b}/{b}",
            lambda b: f"{b}#{b}",
            lambda b: f"{b}%{b}",
            lambda b: f"{b}中文密码{b}",
        ],
    )
    def test_onboard_password_to_observe_and_import_schema_round_trip(
        self, real_key_cm, password_factory
    ):
        """onboard --password 落盘 → observe sqlalchemy_url / import-schema
        resolve_credential 两条建连链均往返无损，且全程输出无明文密码。"""
        import secrets

        from govio.cli.onboard import add_datasource
        from govio.crypto import resolve_credential
        from govio.observe_data.config import DataSourceConfig

        base = secrets.token_urlsafe(6)
        password = password_factory(base)

        # 1. onboard --password 独立密码路径落盘（URL 不含密码位）
        entry = add_datasource(
            "pg", "postgresql://user@host:5432/db", password=password
        )
        assert entry["url"] == "postgresql://user@host:5432/db"
        assert password not in entry["url"]
        assert password not in entry["encrypted_password"]

        # 落盘形态复核（config.yaml 不含明文密码）
        saved = real_key_cm.load()["datasources"]["pg"]
        assert saved["url"] == "postgresql://user@host:5432/db"
        assert password not in real_key_cm.config_path.read_text(encoding="utf-8")

        # 2. observe 链：DataSourceConfig.sqlalchemy_url 回填无损
        cfg = DataSourceConfig(
            url=saved["url"],
            connect_args=saved.get("connect_args", {}),
            encrypted_password=saved["encrypted_password"],
        )
        url_obj = cfg.sqlalchemy_url
        assert url_obj.password == password
        assert password not in str(url_obj)
        assert password not in repr(url_obj)

        # 3. import-schema 链：crypto.resolve_credential 回填无损
        url_obj2, secret = resolve_credential(
            "pg", saved["url"], saved["encrypted_password"]
        )
        assert secret == password
        assert url_obj2.password == password
        assert url_obj2.host == "host"
        assert url_obj2.port == 5432
        assert url_obj2.database == "db"
        assert password not in str(url_obj2)


class TestInteractiveConnectionTest:
    """prompt_datasource_config 添加数据源后自动测试连接（round10 P2）

    成功一行 ✅ 不打扰；失败展示脱敏错误，可重试或询问是否仍要保存（默认否），
    放弃不落盘（返回的 datasources 不含该条目）。
    """

    @pytest.fixture
    def env(self, monkeypatch):
        """onboard 模块引用 + encrypt_value 双点位打桩（不触真实密钥）。"""
        import importlib

        import govio.crypto as crypto_module

        onboard_module = importlib.import_module("govio.cli.onboard")
        monkeypatch.setattr(onboard_module, "encrypt_value", lambda p: f"enc:{p}")
        monkeypatch.setattr(crypto_module, "encrypt_value", lambda p: f"enc:{p}")
        return onboard_module

    def _drive(self, monkeypatch, env, url, results, confirms):
        """驱动交互流：add(url) → done。

        Args:
            results: test_connection 打桩按调用顺序返回的结果列表
            confirms: questionary.confirm 按提问顺序返回的答案列表

        Returns:
            tuple: (prompt_datasource_config 返回值, test_connection 调用记录,
                confirm 提问文本列表)
        """
        calls: list[dict] = []

        def _fake_test(url_, password=None, connect_args=None, timeout=10):
            calls.append({"url": url_, "connect_args": connect_args})
            return results[len(calls) - 1]

        monkeypatch.setattr(env, "test_connection", _fake_test)

        confirm_texts: list[str] = []

        def _confirm(question, default=False):
            confirm_texts.append(question)
            m = MagicMock()
            m.ask.return_value = (
                confirms[len(confirm_texts) - 1]
                if len(confirm_texts) <= len(confirms)
                else default
            )
            return m

        with patch.object(env, "questionary") as mock_q:
            mock_q.select.return_value.ask.side_effect = ["add", "done"]
            # text 依次：数据源名称、URL、prompt_connect_args 的空行结束
            mock_q.text.return_value.ask.side_effect = ["mydb", url, ""]
            mock_q.confirm.side_effect = _confirm
            datasources = env.prompt_datasource_config()
        return datasources, calls, confirm_texts

    def test_success_saves_with_single_check(self, monkeypatch, env, capsys):
        """成功：只测一次、一行 ✅、无额外提问，落盘形态仍为脱敏 URL + 密文。"""
        datasources, calls, confirm_texts = self._drive(
            monkeypatch,
            env,
            "mysql+pymysql://u:p@h/db",
            results=[
                ConnectionTestResult(
                    True, "连接成功: mysql+pymysql://u:***@h/db（SELECT 1 通过）"
                )
            ],
            confirms=[],
        )
        assert len(calls) == 1
        assert calls[0]["url"] == "mysql+pymysql://u:p@h/db"
        assert confirm_texts == []
        assert datasources["mydb"]["url"] == "mysql+pymysql://u:***@h/db"
        assert datasources["mydb"]["encrypted_password"] == "enc:p"
        out = capsys.readouterr().out
        assert "✅" in out
        assert "u:p@h" not in out  # 明文密码 URL 不进输出

    def test_failure_retry_then_success_saves(self, monkeypatch, env, capsys):
        """失败 → 重试 → 成功：保存，且确实测了两次。"""
        datasources, calls, confirm_texts = self._drive(
            monkeypatch,
            env,
            "mysql+pymysql://u:p@h/db",
            results=[
                ConnectionTestResult(False, "连不上: Access denied"),
                ConnectionTestResult(True, "连接成功（SELECT 1 通过）"),
            ],
            confirms=[True],
        )
        assert len(calls) == 2
        assert confirm_texts == ["  是否重试连接测试？"]
        assert "mydb" in datasources
        assert "❌" in capsys.readouterr().out

    def test_failure_abandon_not_saved(self, monkeypatch, env, capsys):
        """失败 → 不重试 → 不保存：放弃不落盘（返回 None）。"""
        datasources, calls, confirm_texts = self._drive(
            monkeypatch,
            env,
            "mysql+pymysql://u:p@h/db",
            results=[ConnectionTestResult(False, "连不上: Access denied")],
            confirms=[False, False],
        )
        assert datasources is None
        assert len(calls) == 1
        assert confirm_texts == [
            "  是否重试连接测试？",
            "  连接不可用，是否仍要保存该数据源？",
        ]
        assert "已放弃添加数据源" in capsys.readouterr().out

    def test_failure_save_anyway(self, monkeypatch, env, capsys):
        """失败 → 不重试 → 仍要保存：落盘并标注连接未验证。"""
        datasources, _calls, _confirms = self._drive(
            monkeypatch,
            env,
            "mysql+pymysql://u:p@h/db",
            results=[ConnectionTestResult(False, "连不上: Access denied")],
            confirms=[False, True],
        )
        assert "mydb" in datasources
        assert "连接未验证" in capsys.readouterr().out

    def test_failure_output_masked_with_real_test_connection(
        self, monkeypatch, env, capsys
    ):
        """不打桩 test_connection：驱动报错内嵌明文密码，交互输出全程脱敏。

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

        confirm_answers = [False, False]  # 不重试、不保存 → 放弃
        confirm_idx = {"i": 0}

        def _confirm(question, default=False):
            m = MagicMock()
            m.ask.return_value = confirm_answers[confirm_idx["i"]]
            confirm_idx["i"] += 1
            return m

        with patch.object(env, "questionary") as mock_q:
            mock_q.select.return_value.ask.side_effect = ["add", "done"]
            mock_q.text.return_value.ask.side_effect = [
                "mydb",
                f"mysql+pymysql://root:{secret}@h:3306/db",
                "",
            ]
            mock_q.confirm.side_effect = _confirm
            datasources = env.prompt_datasource_config()

        assert datasources is None  # 放弃不落盘
        out = capsys.readouterr().out
        assert secret not in out
        assert "***" in out
        assert "❌ 连接测试失败: 连不上:" in out
