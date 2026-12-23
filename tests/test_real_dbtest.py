"""连接测试真实库（wslc 容器）端到端验证（round10 P2）

默认跳过；设置 ``GOVIO_REAL_DB=1`` 后执行。容器由本文件自行起停：
``wslc run -d`` 起 mysql:8 / postgres:17 / trino:483（宿主端口 13306→3306、
15432→5432、18080→8080，与 test_real_import_schema.py 同约定；容器名用
govio-p2-* 前缀避免与 N1 用例撞名），用完 ``wslc stop`` + ``wslc remove``
清理，``wslc list`` 无残留。wslc 用法近似 docker（默认
``C:\\Program Files\\WSL\\wslc``，可用 GOVIO_WSLC 覆盖）。

覆盖 acceptance：mysql/postgres/trino/duckdb（本地文件）四源类型
``test_connection`` / ``DatabaseManager.ping`` / ``onboard --test-datasource``
端到端（✅ 退出 0、config.yaml 零写入）；错误口令（mysql）/ 错误端口
（postgres）负例各一（一行可读脱敏报错 + 非零退出）。密码运行期生成
（GitGuardian 安全门：不落明文字面量），可用 GOVIO_IT_PASSWORD 固定复现。
"""

import os
import secrets
import subprocess
import sys
import time
import urllib.request

import duckdb
import psycopg
import pymysql
import pytest

from govio import crypto

# pytest 会收集模块内一切 test_* 名字（含 import 进来的函数），别名规避误收集
from govio.dbtest import test_connection as _test_connection
from govio.observe_data.config import DataSourceConfig
from govio.observe_data.core.database import DatabaseManager

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.getenv("GOVIO_REAL_DB") != "1",
        reason="GOVIO_REAL_DB=1 才执行真实库集成测试",
    ),
]

_WSLC = os.getenv("GOVIO_WSLC", r"C:\Program Files\WSL\wslc")
# 容器口令运行期生成（GitGuardian 安全门：不落明文字面量），可用
# GOVIO_IT_PASSWORD 固定复现；同一进程内起容器与连库共用。
# token_urlsafe 字符集 [A-Za-z0-9_-] 不含 URL 保留字符，可安全内嵌 URL
_PASSWORD = os.getenv("GOVIO_IT_PASSWORD") or secrets.token_urlsafe(12)

# 容器规格：wslc run -d --name <name> [-p 映射]... [-e 环境变量]... <image>
_CONTAINERS = {
    "mysql": {
        "name": "govio-p2-mysql8",
        "image": "mysql:8",
        "ports": ["13306:3306"],
        "env": [f"MYSQL_ROOT_PASSWORD={_PASSWORD}"],
    },
    "postgres": {
        "name": "govio-p2-pg17",
        "image": "postgres:17",
        "ports": ["15432:5432"],
        "env": [f"POSTGRES_PASSWORD={_PASSWORD}"],
    },
    "trino": {
        "name": "govio-p2-trino483",
        "image": "trino:483",
        "ports": ["18080:8080"],
        "env": [],
    },
}

# 建连超时宽松值（容器网络就绪后首连可能偏慢）
_TIMEOUT = 15


def _wslc(*args: str, timeout: int = 300) -> subprocess.CompletedProcess:
    return subprocess.run(
        [_WSLC, *args], capture_output=True, text=True, timeout=timeout, check=False
    )


def _wait_until(probe, desc: str, deadline: float = 180.0) -> None:
    """轮询等待就绪（容器初始化），超时抛 AssertionError。"""
    end = time.time() + deadline
    last_err: Exception | None = None
    while time.time() < end:
        try:
            probe()
        except Exception as e:  # 就绪探测统一重试
            last_err = e
            time.sleep(3)
        else:
            return
    raise AssertionError(f"{desc} 就绪超时: {last_err}")


def _probe_mysql() -> None:
    conn = pymysql.connect(
        host="localhost", port=13306, user="root", password=_PASSWORD
    )
    conn.close()


def _probe_postgres() -> None:
    conn = psycopg.connect(
        host="localhost", port=15432, user="postgres", password=_PASSWORD
    )
    conn.close()


def _probe_trino() -> None:
    with urllib.request.urlopen("http://localhost:18080/v1/info", timeout=5) as resp:
        assert resp.status == 200


@pytest.fixture(scope="module")
def containers():
    """起 mysql:8 / postgres:17 / trino:483 三个容器，用完 stop + remove 清理。"""
    started = []
    for spec in _CONTAINERS.values():
        # 清掉同名残留（上次异常退出遗留），保证幂等
        _wslc("stop", spec["name"])
        _wslc("remove", spec["name"])
        args = ["run", "-d", "--name", spec["name"]]
        for mapping in spec["ports"]:
            args += ["-p", mapping]
        for env in spec["env"]:
            args += ["-e", env]
        args.append(spec["image"])
        proc = _wslc(*args, timeout=900)
        assert proc.returncode == 0, f"启动容器 {spec['name']} 失败: {proc.stderr}"
        started.append(spec["name"])
    try:
        _wait_until(_probe_mysql, "mysql:8")
        _wait_until(_probe_postgres, "postgres:17")
        _wait_until(_probe_trino, "trino:483")
        yield
    finally:
        for name in started:
            _wslc("stop", name)
            _wslc("remove", name)


@pytest.fixture(scope="module")
def duckdb_file(tmp_path_factory):
    """本地 duckdb 文件（第四源类型，无需容器）。"""
    db = tmp_path_factory.mktemp("p2-duckdb") / "meta.duckdb"
    conn = duckdb.connect(str(db))
    conn.execute("CREATE TABLE t(x INTEGER)")
    conn.close()
    return str(db)


@pytest.fixture
def fake_key(tmp_path, monkeypatch):
    """真实 Fernet 密钥落 tmp（不触碰 ~/.govio/.key）。"""
    monkeypatch.setattr(crypto, "DEFAULT_KEY_PATH", tmp_path / ".key")
    return tmp_path / ".key"


def _mysql_url(password: str | None = None) -> str:
    return f"mysql+pymysql://root:{password or _PASSWORD}@localhost:13306"


def _postgres_url(port: int = 15432) -> str:
    return f"postgresql+psycopg://postgres:{_PASSWORD}@localhost:{port}/postgres"


_TRINO_URL = "trino+http://govio@localhost:18080/memory"


def _manager(url: str) -> DatabaseManager:
    """onboard 同款落盘形态：脱敏 URL + encrypted_password（trino 无密码位）。"""
    masked, password = crypto.parse_password_from_url(url)
    cfg: dict = {"url": masked, "connect_args": {}}
    if password:
        cfg["encrypted_password"] = crypto.encrypt_value(password)
    return DatabaseManager({"ds": DataSourceConfig(**cfg)})


def _run_cli(monkeypatch, capsys, tmp_path, *argv) -> tuple[int, str, str]:
    """以 govio-cli 真实入口执行 onboard --test-datasource，HOME 隔离到 tmp。"""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["govio-cli", *argv])
    from govio.cli.main import main

    code = 0
    try:
        main()
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else 1
    captured = capsys.readouterr()
    return code, captured.out, captured.err


# ---------------------------------------------------------------------------
# test_connection：四源类型正例
# ---------------------------------------------------------------------------


def test_test_connection_mysql(containers):
    result = _test_connection(_mysql_url(), timeout=_TIMEOUT)
    assert result.ok, result.message
    assert "SELECT 1 通过" in result.message
    assert _PASSWORD not in result.message


def test_test_connection_postgres(containers):
    result = _test_connection(_postgres_url(), timeout=_TIMEOUT)
    assert result.ok, result.message
    assert _PASSWORD not in result.message


def test_test_connection_trino(containers):
    result = _test_connection(_TRINO_URL, timeout=_TIMEOUT)
    assert result.ok, result.message


def test_test_connection_duckdb(duckdb_file):
    result = _test_connection(f"duckdb://{duckdb_file}")
    assert result.ok, result.message


# ---------------------------------------------------------------------------
# DatabaseManager.ping：四源类型正例（凭据经 resolve_credential 解密回填）
# ---------------------------------------------------------------------------


def test_ping_mysql(containers, fake_key):
    result = _manager(_mysql_url()).ping("ds")
    assert result.ok, result.message
    assert _PASSWORD not in result.message


def test_ping_postgres(containers, fake_key):
    result = _manager(_postgres_url()).ping("ds")
    assert result.ok, result.message


def test_ping_trino(containers, fake_key):
    result = _manager(_TRINO_URL).ping("ds")
    assert result.ok, result.message


def test_ping_duckdb(duckdb_file, fake_key):
    result = _manager(f"duckdb://{duckdb_file}").ping("ds")
    assert result.ok, result.message


# ---------------------------------------------------------------------------
# onboard --test-datasource 端到端：四源类型 ✅ 退出 0 + config.yaml 零写入
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "url_fixture",
    ["mysql", "postgres", "trino", "duckdb"],
)
def test_cli_test_datasource_success(
    containers, duckdb_file, monkeypatch, capsys, tmp_path, url_fixture
):
    urls = {
        "mysql": _mysql_url(),
        "postgres": _postgres_url(),
        "trino": _TRINO_URL,
        "duckdb": f"duckdb://{duckdb_file}",
    }
    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        tmp_path,
        "onboard",
        "--test-datasource",
        "--url",
        urls[url_fixture],
    )
    assert code == 0, err
    assert "✅" in out
    # 全程零落盘：HOME 隔离目录下不产生任何配置文件
    assert not (tmp_path / ".govio" / "config.yaml").exists()


def test_cli_test_datasource_password_flag_separate(
    containers, monkeypatch, capsys, tmp_path
):
    """--password 独立传入（URL 不含密码）：真实认证成功，输出不含明文密码。"""
    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        tmp_path,
        "onboard",
        "--test-datasource",
        "--url",
        "mysql+pymysql://root@localhost:13306",
        "--password",
        _PASSWORD,
    )
    assert code == 0, err
    assert "✅" in out
    assert _PASSWORD not in out + err


# ---------------------------------------------------------------------------
# 负例：错误口令（mysql）/ 错误端口（postgres）——一行可读脱敏报错 + 非零退出
# ---------------------------------------------------------------------------


def test_wrong_password_mysql(containers, fake_key, monkeypatch, capsys, tmp_path):
    wrong_password = f"wrong{secrets.token_urlsafe(8)}"
    url = _mysql_url(password=wrong_password)

    result = _test_connection(url, timeout=_TIMEOUT)
    assert not result.ok
    assert result.message.startswith("连不上:")
    assert "\n" not in result.message
    assert wrong_password not in result.message
    assert _PASSWORD not in result.message

    # ping 同款负例（密文落盘形态）
    ping_result = _manager(url).ping("ds")
    assert not ping_result.ok
    assert wrong_password not in ping_result.message

    # CLI：❌ + 非零退出 + 输出脱敏
    code, out, err = _run_cli(
        monkeypatch, capsys, tmp_path, "onboard", "--test-datasource", "--url", url
    )
    assert code == 1
    assert "❌" in err
    assert wrong_password not in out + err
    assert _PASSWORD not in out + err


def test_wrong_port_postgres(containers, monkeypatch, capsys, tmp_path):
    """错误端口（15999 无监听）：连接拒绝快速失败，一行可读报错 + 非零退出。"""
    url = _postgres_url(port=15999)

    result = _test_connection(url, timeout=_TIMEOUT)
    assert not result.ok
    assert result.message.startswith("连不上:")
    assert "\n" not in result.message

    code, out, err = _run_cli(
        monkeypatch, capsys, tmp_path, "onboard", "--test-datasource", "--url", url
    )
    assert code == 1
    assert "❌" in err
    assert _PASSWORD not in out + err
