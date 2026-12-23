"""dbtest.test_connection 与 DatabaseManager.ping 单元测试（round10 P2）

SQLAlchemy 源打桩 create_engine（不真连）；duckdb 走真实本地文件/目录与
跨进程锁占用（纯 pip 依赖，离线可跑）；超时真实网络行为用不可达地址
10.255.255.1 验证（时间断言宽松留余量）。wslc 真实库端到端见
test_real_dbtest.py（GOVIO_REAL_DB=1）。
"""

import secrets
import subprocess
import sys
import threading
import time
import urllib.parse
from dataclasses import FrozenInstanceError

import duckdb
import pytest
from sqlalchemy.engine import URL, make_url

from govio import crypto, dbtest
from govio.dbtest import DEFAULT_TIMEOUT, ConnectionTestResult
from govio.observe_data.config import DataSourceConfig
from govio.observe_data.core.database import DatabaseManager

# pytest 会收集模块内一切 test_* 名字（含 import 进来的函数），统一经
# dbtest.test_connection 调用避免误收集
_test_connection = dbtest.test_connection

# ---------------------------------------------------------------------------
# 打桩夹具：sqlalchemy.create_engine
# ---------------------------------------------------------------------------


class _FakeConn:
    def __init__(self, state: dict) -> None:
        self._state = state
        self.closed = False

    def execute(self, *_args, **_kwargs):
        if self._state["probe_error"] is not None:
            raise self._state["probe_error"]

    def close(self) -> None:
        self.closed = True


class _FakeEngine:
    def __init__(self, state: dict) -> None:
        self._state = state
        self.disposed = False

    def connect(self):
        if self._state["connect_type_error_once"]:
            # 模拟真实驱动形态：TypeError 在 engine.connect()（dbapi 参数绑定）
            # 阶段才抛，此时 engine 已构造（PR #40 评审 minor 3 的 dispose 路径）
            self._state["connect_type_error_once"] = False
            raise TypeError(
                "connect() got an unexpected keyword argument 'connect_timeout'"
            )
        if self._state["connect_error"] is not None:
            raise self._state["connect_error"]
        conn = _FakeConn(self._state)
        self._state["conns"].append(conn)
        return conn

    def dispose(self) -> None:
        self.disposed = True


@pytest.fixture
def sa_stub(monkeypatch):
    """打桩 sqlalchemy.create_engine：记录 URL/connect_args，可注入建连/探测异常。

    dbtest._test_sqlalchemy 在函数内 `from sqlalchemy import create_engine`，
    调用时读取 sqlalchemy 模块属性，故 patch 包属性即生效（与
    test_observe_multi_db.py 同款口径）。
    """
    state: dict = {
        "calls": [],
        "engines": [],
        "conns": [],
        "connect_error": None,
        "probe_error": None,
        # 含这些键的 connect_args 触发 TypeError（模拟驱动拒绝超时注入）
        "reject_keys": None,
        # True 时首个 engine 的 connect() 抛一次性 TypeError（engine 已构造）
        "connect_type_error_once": False,
    }

    def _fake_create_engine(url, connect_args=None):
        args = dict(connect_args or {})
        # 先记录再拒绝：回退重试用例需看到两次尝试的 connect_args
        state["calls"].append({"url": url, "connect_args": args})
        reject = state["reject_keys"]
        if reject:
            for key in reject:
                if key in args:
                    raise TypeError(
                        f"connect() got an unexpected keyword argument '{key}'"
                    )
        engine = _FakeEngine(state)
        state["engines"].append(engine)
        return engine

    monkeypatch.setattr("sqlalchemy.create_engine", _fake_create_engine)
    return state


@pytest.fixture
def fake_key(tmp_path, monkeypatch):
    """真实 Fernet 密钥落 tmp（不触碰 ~/.govio/.key）。"""
    monkeypatch.setattr(crypto, "DEFAULT_KEY_PATH", tmp_path / ".key")
    return tmp_path / ".key"


# ---------------------------------------------------------------------------
# SQLAlchemy 源：归一 / 超时注入 / 结果分类
# ---------------------------------------------------------------------------


def test_mysql_normalized_url_and_timeout_injected(sa_stub):
    """mysql:// 归一为 mysql+pymysql://（URL 对象建连），默认注入 connect_timeout=10。

    密码运行期生成（GitGuardian：不落明文字面量，PR #40 owner 评审 blocker
    处置同款口径，按更严格标准覆盖 URL 内嵌形态）。
    """
    secret = f"sec-{secrets.token_urlsafe(6)}"
    result = _test_connection(f"mysql://u:{secret}@h:3306/db")
    assert result.ok
    call = sa_stub["calls"][0]
    assert isinstance(call["url"], URL)
    assert call["url"].render_as_string(hide_password=False) == (
        f"mysql+pymysql://u:{secret}@h:3306/db"
    )
    assert call["connect_args"] == {"connect_timeout": DEFAULT_TIMEOUT}
    assert "连接成功" in result.message
    assert "SELECT 1 通过" in result.message
    # 出参脱敏：URL 对象渲染自动打码，明文密码不进 message
    assert secret not in result.message
    assert "u:***@h" in result.message


def test_postgres_normalized_and_timeout_injected(sa_stub):
    result = _test_connection("postgres://u:p@h:5432/db", timeout=5)
    assert result.ok
    call = sa_stub["calls"][0]
    assert (
        call["url"].render_as_string(hide_password=False)
        == "postgresql+psycopg://u:p@h:5432/db"
    )
    assert call["connect_args"] == {"connect_timeout": 5}


def test_trino_http_scheme_and_request_timeout(sa_stub):
    """trino+http:// 归一为 trino:// + http_scheme，超时经驱动签名探测注入 request_timeout。"""
    result = _test_connection("trino+http://govio@h:8080/memory", timeout=7)
    assert result.ok
    call = sa_stub["calls"][0]
    assert (
        call["url"].render_as_string(hide_password=False)
        == "trino://govio@h:8080/memory"
    )
    assert call["connect_args"] == {"http_scheme": "http", "request_timeout": 7.0}


def test_user_connect_args_timeout_not_overridden(sa_stub):
    """用户显式 connect_timeout 优先，超时注入不覆盖。"""
    result = _test_connection(
        "mysql+pymysql://u:p@h/db", connect_args={"connect_timeout": 30}
    )
    assert result.ok
    assert sa_stub["calls"][0]["connect_args"] == {"connect_timeout": 30}


def test_user_connect_args_merged_after_driver_args(sa_stub):
    """用户 connect_args 与归一注入的驱动参数合并透传（用户显式键优先）。"""
    result = _test_connection(
        "trino+http://govio@h:8080/memory", connect_args={"http_scheme": "https"}
    )
    assert result.ok
    assert sa_stub["calls"][0]["connect_args"]["http_scheme"] == "https"


def test_password_param_backfilled_into_url_object(sa_stub):
    """password 参数经 URL.set(password=...) 回填（不拼接 URL 字符串）。

    特殊字符密码运行期构造（secrets 基础串拼 @ : / 中文 #；GitGuardian：
    不落明文字面量，PR #40 owner 评审 blocker 处置）。
    """
    base = secrets.token_urlsafe(6)
    secret = f"{base[:3]}@{base[3:]}:w/中文#"
    result = _test_connection("mysql+pymysql://u@h:3306/db", password=secret)
    assert result.ok
    call = sa_stub["calls"][0]
    assert isinstance(call["url"], URL)
    assert call["url"].password == secret
    assert secret not in result.message
    assert secret not in str(call["url"])


def test_url_object_input_accepted(sa_stub):
    """SQLAlchemy URL 对象直接可用（ping 链路口径）。"""
    result = _test_connection(make_url("mysql+pymysql://u:p@h:3306/db"))
    assert result.ok
    assert isinstance(sa_stub["calls"][0]["url"], URL)


def test_connect_failure_single_line_masked(sa_stub):
    """建连失败归「连不上」，异常收敛为一行、剥背景链接尾缀、明文密码脱敏。

    密码运行期生成并 f-string 拼入模拟报错（GitGuardian：不落明文字面量，
    PR #40 owner 评审 blocker 处置）；断言更强：生成明文不得出现在消息中。
    """
    secret = f"sec-{secrets.token_urlsafe(9)}"
    sa_stub["connect_error"] = RuntimeError(
        "(pymysql.err.OperationalError) (1045, \"Access denied for user 'root'@'h' "
        f'(using password: {secret})")\n'
        "(Background on this error at: https://sqlalche.me/e/20/e3q8)"
    )
    result = _test_connection(f"mysql+pymysql://root:{secret}@h:3306/db")
    assert not result.ok
    assert result.message.startswith("连不上:")
    assert "\n" not in result.message
    assert secret not in result.message
    assert "sqlalche.me" not in result.message
    assert "Access denied" in result.message
    # 建连失败时已构造的 engine 即弃（PR #40 评审 minor 3）
    assert sa_stub["engines"][0].disposed


def test_probe_failure_distinguished_from_connect_failure(sa_stub):
    """连上但 SELECT 1 失败（如权限受限账号）单独归类。"""
    sa_stub["probe_error"] = RuntimeError(
        "SELECT command denied to user 'viewer'@'h' (need SELECT privilege)"
    )
    result = _test_connection("mysql+pymysql://viewer@h:3306/db")
    assert not result.ok
    assert result.message.startswith("连上但探测语句失败:")


@pytest.mark.parametrize("exc_cls_name", ["TrinoConnectionError", "TrinoAuthError"])
def test_trino_probe_stage_connection_error_classified_as_unreachable(
    sa_stub, exc_cls_name
):
    """trino 方言 connect() 惰性：连接级失败在探测时抛出，仍归「连不上」。"""
    from sqlalchemy.exc import OperationalError

    orig = type(exc_cls_name, (Exception,), {})(
        "failed to execute: Connection to h timed out"
    )
    sa_stub["probe_error"] = OperationalError("SELECT 1", {}, orig)
    result = _test_connection("trino://govio@h:8080/memory")
    assert not result.ok
    assert result.message.startswith("连不上:")


def test_timeout_injection_rejected_falls_back_with_note(sa_stub):
    """驱动拒绝超时参数（TypeError）：移除后重试成功，message 升级为无超时口径。"""
    sa_stub["reject_keys"] = {"connect_timeout"}
    result = _test_connection("mysql+pymysql://u:p@h/db")
    assert result.ok
    assert len(sa_stub["calls"]) == 2
    assert "connect_timeout" in sa_stub["calls"][0]["connect_args"]
    assert "connect_timeout" not in sa_stub["calls"][1]["connect_args"]
    assert "超时参数 connect_timeout 被驱动拒绝，实际以无超时连接" in result.message


def test_typeerror_at_connect_disposes_old_engine(sa_stub):
    """TypeError 在 engine.connect() 阶段抛出时：旧 engine 替换前即弃。

    真实驱动的 TypeError 多在 connect()（dbapi 参数绑定）而非 create_engine
    阶段抛出，此时旧 engine 已构造，不 dispose 即违反「每次测试独立建连
    即弃」纪律（PR #40 评审 minor 3）。
    """
    sa_stub["connect_type_error_once"] = True
    result = _test_connection("mysql+pymysql://u:p@h/db")
    assert result.ok
    assert len(sa_stub["engines"]) == 2
    assert sa_stub["engines"][0].disposed  # 旧 engine 重试前已即弃
    assert sa_stub["engines"][1].disposed  # 新 engine 正常收尾即弃
    assert "被驱动拒绝，实际以无超时连接" in result.message


def test_probe_failure_carries_upgraded_timeout_note(sa_stub):
    """note 三出口一致（评审 N2）：重试建连成功后，探测失败出口同样携带升级 note。"""
    sa_stub["reject_keys"] = {"connect_timeout"}
    sa_stub["probe_error"] = RuntimeError("SELECT command denied")
    result = _test_connection("mysql+pymysql://u:p@h/db")
    assert not result.ok
    assert result.message.startswith("连上但探测语句失败:")
    assert "超时参数 connect_timeout 被驱动拒绝，实际以无超时连接" in result.message


def test_engine_and_conn_disposed_after_test(sa_stub):
    """每次测试独立建连即弃：连接关闭、引擎 dispose（不做连接池复用）。"""
    result = _test_connection("mysql+pymysql://u:p@h/db")
    assert result.ok
    assert sa_stub["conns"][0].closed
    assert sa_stub["engines"][0].disposed


def test_unsupported_scheme_readable_failure(sa_stub):
    """非平台支持的 scheme 可读拒绝，不发起连接。"""
    result = _test_connection("sqlite:///x.db")
    assert not result.ok
    assert "不支持的数据源类型" in result.message
    assert sa_stub["calls"] == []


def test_invalid_url_masked_failure():
    """URL 字符串解析失败：可读报错，只展示脱敏 URL、不泄明文密码。"""
    secret = f"sec-{secrets.token_urlsafe(6)}"
    result = _test_connection(f"mysql://u:{secret}@:bad:port/db")
    assert not result.ok
    assert result.message.startswith("连不上:")
    assert "连接 URL 不合法" in result.message
    assert secret not in result.message
    assert "mysql://u:***@:bad:port/db" in result.message


# ---------------------------------------------------------------------------
# duckdb 单独路径（真实本地文件/目录/锁占用）
# ---------------------------------------------------------------------------


def _make_duckdb_file(path):
    conn = duckdb.connect(str(path))
    conn.execute("CREATE TABLE t(x INTEGER)")
    conn.close()
    return path


def test_duckdb_file_success(tmp_path):
    db = _make_duckdb_file(tmp_path / "x.duckdb")
    result = _test_connection(f"duckdb://{db}")
    assert result.ok
    assert "连接成功" in result.message
    assert "SELECT 1 通过" in result.message
    assert str(db) in result.message


def test_duckdb_missing_path(tmp_path):
    result = _test_connection(f"duckdb://{tmp_path / 'nope.duckdb'}")
    assert not result.ok
    assert result.message.startswith("连不上:")
    assert "路径不存在" in result.message


def test_duckdb_empty_path():
    result = _test_connection("duckdb://")
    assert not result.ok
    assert "缺少路径" in result.message


def test_duckdb_directory_mode_success(tmp_path):
    """目录模式与 DatabaseManager._ensure 口径一致：内存连接 + file_search_path。"""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    result = _test_connection(f"duckdb://{data_dir}")
    assert result.ok


def test_duckdb_url_object_branch(tmp_path):
    """URL 对象形态的 duckdb 入参（防御分支）：三斜杠 Windows 盘符剥首斜杠。"""
    db = _make_duckdb_file(tmp_path / "x.duckdb")
    result = _test_connection(make_url("duckdb:///" + str(db).replace("\\", "/")))
    assert result.ok, result.message


def test_real_driver_bogus_connect_args_readable_failure():
    """真实驱动路径（不打桩）：非法 connect_args 键的 TypeError 收敛为可读
    「连不上」一行消息，不抛堆栈（dbapi 参数绑定先于网络 I/O，快速失败）。

    note 钉住（评审 M4）：重试仍失败时只陈述「被拒绝、已移除重试」事实，
    不得声称「实际以无超时连接」（那会误归因超时注入且暗示建连成功）。"""
    result = _test_connection(
        "mysql+pymysql://u:p@127.0.0.1:1/db", connect_args={"bogus_arg": 1}
    )
    assert not result.ok
    assert result.message.startswith("连不上:")
    assert "bogus_arg" in result.message
    assert "\n" not in result.message
    assert "超时参数 connect_timeout 被驱动拒绝，已移除后重试" in result.message
    assert "实际以无超时连接" not in result.message


def test_duckdb_locked_same_process_readable_error(tmp_path):
    """同进程已有读写连接时 read_only 打开失败：可读报错（open 失败分类）。"""
    db = _make_duckdb_file(tmp_path / "x.duckdb")
    holder = duckdb.connect(str(db))
    try:
        result = _test_connection(f"duckdb://{db}")
    finally:
        holder.close()
    assert not result.ok
    assert result.message.startswith("连不上:")
    assert "duckdb 打开失败" in result.message
    assert "\n" not in result.message


def test_duckdb_locked_cross_process_readable_error(tmp_path):
    """外部写进程占用（真实锁冲突场景）：可读报错，消息收敛为一行。

    哨兵同步消除固定 sleep（评审 M3 防 CI flake）：holder 子进程
    duckdb.connect 成功后打印 LOCK_HELD 哨兵行，父进程读线程 + join(timeout)
    等待（deadline 兑底）；子进程崩溃时 stderr 合流进 stdout，readline 读到
    traceback 首行或 EOF，断言消息直接给出诊断。
    """
    db = _make_duckdb_file(tmp_path / "x.duckdb")
    script = (
        "import duckdb, time\n"
        f"conn = duckdb.connect(r'{db}')\n"
        "print('LOCK_HELD', flush=True)\n"
        "time.sleep(60)\n"
    )
    holder = subprocess.Popen(
        [sys.executable, "-c", script],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
    )
    try:
        sentinel: list[str] = []
        reader = threading.Thread(
            target=lambda: sentinel.append(holder.stdout.readline()), daemon=True
        )
        reader.start()
        reader.join(timeout=60)  # deadline 兑底：冷启动重载也不致于永久阻塞
        assert not reader.is_alive(), "等待 holder 进程持锁哨兵超时"
        assert sentinel and sentinel[0].strip() == "LOCK_HELD", (
            f"holder 进程未能持有写锁: {sentinel}"
        )
        result = _test_connection(f"duckdb://{db}")
    finally:
        holder.kill()
        holder.wait()
    assert not result.ok
    assert result.message.startswith("连不上:")
    assert "duckdb 打开失败" in result.message
    assert "\n" not in result.message
    assert str(db) in result.message


# ---------------------------------------------------------------------------
# DatabaseManager.ping（已落盘数据源程序化测试）
# ---------------------------------------------------------------------------


@pytest.fixture
def ping_stub(monkeypatch):
    """打桩 database 模块内绑定的 test_connection，记录入参。"""
    calls: list[dict] = []

    def _fake(url, password=None, connect_args=None, timeout=DEFAULT_TIMEOUT):
        calls.append(
            {
                "url": url,
                "password": password,
                "connect_args": connect_args,
                "timeout": timeout,
            }
        )
        return ConnectionTestResult(True, "stub ok")

    monkeypatch.setattr("govio.observe_data.core.database.test_connection", _fake)
    return calls


def test_ping_reuses_resolve_credential(ping_stub, fake_key, monkeypatch):
    """ping 复用凭据单点：脱敏 URL + encrypted_password 经 resolve_credential
    解密回填为 URL 对象后交给 test_connection，明文密码不进字符串。"""
    import govio.observe_data.config as config_module

    spy_calls: list[tuple] = []
    real_resolve = config_module.resolve_credential

    def _spy(ds_name, url, encrypted_password):
        spy_calls.append((ds_name, url, encrypted_password))
        return real_resolve(ds_name, url, encrypted_password)

    monkeypatch.setattr(config_module, "resolve_credential", _spy)

    # 特殊字符（@ 与非 ASCII）明文密码运行期生成（GitGuardian：不落明文字面量）
    plaintext = f"{secrets.token_urlsafe(4)}@päss-{secrets.token_urlsafe(3)}"
    secret = crypto.encrypt_value(plaintext)
    manager = DatabaseManager(
        {
            "my": DataSourceConfig(
                url="mysql+pymysql://root:***@h:3306/db",
                encrypted_password=secret,
                connect_args={"charset": "utf8mb4"},
            )
        }
    )
    result = manager.ping("my")
    assert result.ok
    # resolve_credential 单点被复用（解密回填走凭据单点）
    assert spy_calls == [("", "mysql+pymysql://root:***@h:3306/db", secret)]
    call = ping_stub[0]
    assert isinstance(call["url"], URL)
    assert call["url"].password == plaintext  # 特殊字符往返无损
    assert plaintext not in str(call["url"])
    assert call["connect_args"] == {"charset": "utf8mb4"}


def test_ping_plaintext_url_passthrough(ping_stub):
    """明文直构 DataSourceConfig（tests 口径）同样可 ping。"""
    manager = DatabaseManager(
        {"my": DataSourceConfig(url="postgresql://u:p@h:5432/db")}
    )
    assert manager.ping("my").ok
    assert isinstance(ping_stub[0]["url"], URL)


def test_ping_duckdb_passes_raw_string_url(ping_stub):
    """duckdb 无凭据：字符串 URL 直传（与 _ensure 分支口径一致）。"""
    manager = DatabaseManager({"d": DataSourceConfig(url="duckdb:///tmp/x.duckdb")})
    assert manager.ping("d").ok
    assert ping_stub[0]["url"] == "duckdb:///tmp/x.duckdb"


def test_ping_unknown_datasource_raises_value_error(ping_stub):
    manager = DatabaseManager({})
    with pytest.raises(ValueError, match="数据源不存在"):
        manager.ping("nope")


def test_ping_credential_failure_returns_masked_result(ping_stub):
    """凭据解析失败（脱敏 URL 缺密文）收敛为 ok=False 可读结果，不抛堆栈。"""
    manager = DatabaseManager(
        {"my": DataSourceConfig(url="mysql+pymysql://root:***@h:3306/db")}
    )
    result = manager.ping("my")
    assert not result.ok
    assert "凭据解析失败" in result.message
    assert "'my'" in result.message
    assert ping_stub == []  # 未建连


def test_ping_does_not_cache_connections(ping_stub):
    """每次 ping 独立建连即弃，不进 _engines/_duckdb_conns 缓存。"""
    manager = DatabaseManager({"my": DataSourceConfig(url="mysql://u:p@h/db")})
    manager.ping("my")
    manager.ping("my")
    assert len(ping_stub) == 2
    assert not manager._engines
    assert not manager._duckdb_conns


def test_ping_end_to_end_with_real_duckdb(tmp_path):
    """不打桩：ping 真实 duckdb 文件数据源（存在 → ok；不存在 → 可读失败）。"""
    db = _make_duckdb_file(tmp_path / "x.duckdb")
    manager = DatabaseManager(
        {
            "good": DataSourceConfig(url=f"duckdb://{db}"),
            "bad": DataSourceConfig(url=f"duckdb://{tmp_path / 'nope.duckdb'}"),
        }
    )
    assert manager.ping("good").ok
    bad = manager.ping("bad")
    assert not bad.ok
    assert "路径不存在" in bad.message


# ---------------------------------------------------------------------------
# 超时真实网络行为（不可达地址，宽松时间断言）
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "mysql+pymysql://u:p@10.255.255.1:3306/db",
        "postgresql+psycopg://u:p@10.255.255.1:5432/db",
    ],
)
def test_timeout_unreachable_host_returns_within_budget(url):
    """不可达主机在设定超时内返回（timeout=2，宽松上限 10s），不长时间挂起。"""
    start = time.monotonic()
    result = _test_connection(url, timeout=2)
    elapsed = time.monotonic() - start
    assert not result.ok
    assert result.message.startswith("连不上:")
    assert "\n" not in result.message
    assert elapsed < 10, f"超时未生效: {elapsed:.1f}s"


def test_result_is_frozen_dataclass():
    """ConnectionTestResult 为不可变结构化结果（ok + message）。"""
    result = ConnectionTestResult(True, "ok")
    assert result.ok and result.message == "ok"
    with pytest.raises(FrozenInstanceError):
        result.ok = False  # type: ignore[misc]


def test_no_plaintext_password_in_exception_path(sa_stub):
    """特殊字符密码在驱动报错内嵌编码形态时同样脱敏（mask_password 双形态兜底）。

    基础串运行期生成（secrets）后拼 @/: 特殊字符，编码形态由 quote 派生
    （GitGuardian：不落明文字面量，PR #40 owner 评审 blocker 处置），保持
    「双形态兜底脱敏」测试意图不变。
    """
    base = secrets.token_urlsafe(8)
    secret = f"{base[:3]}@{base[3:6]}:{base[6:]}"  # 含 @ 与 : → quote 形态异于明文
    quoted = urllib.parse.quote(secret, safe="")
    assert quoted != secret  # 特殊字符前提自证
    sa_stub["connect_error"] = RuntimeError(
        f"Access denied for user 'root'@'h' (using password: {quoted})"
    )
    result = _test_connection("mysql+pymysql://root@h/db", password=secret)
    assert not result.ok
    assert secret not in result.message
    assert quoted not in result.message
    assert "***" in result.message
