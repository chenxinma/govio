"""meta import-schema 真实库（wslc 容器）端到端集成验证（issue #30 / N1）

默认跳过；设置 ``GOVIO_REAL_DB=1`` 后执行。容器由本文件自行起停：
``wslc run -d`` 起 mysql:8 / postgres:17 / trino:483（宿主端口 13306→3306、
15432→5432、18080→8080），用完 ``wslc stop`` + ``wslc remove`` 清理。wslc 用法
近似 docker（默认 ``C:\Program Files\WSL\wslc``，可用 GOVIO_WSLC 覆盖）。

对三种数据源各跑一遍 ``meta import-schema --datasource <名>`` 一步式，断言与
手工两步式 ``meta meta`` + ``meta graph`` 结果等价（五个 CSV 产物逐行一致、
两份校验报告均 pass）。样例 schema ``govio_import_it`` 由宿主 Python 客户端建
（避免 wslc exec 命令行中文双重编码陷阱，见 docs/tasks/V6-cli-verify/progress.md
遗留问题 1）。trino:483 镜像自带 memory catalog，样例建在 memory.govio_import_it。
"""

import argparse
import json
import os
import secrets
import subprocess
import time
import urllib.request

import psycopg
import pymysql
import pytest
from trino.dbapi import connect as trino_connect

from govio import crypto
from govio.cli.meta import cmd_graph, cmd_import_schema, cmd_meta
from govio.cli.meta import commands as meta_commands
from govio.cli.meta import graph_ops as meta_graph_ops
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
# GOVIO_IT_PASSWORD 固定复现；同一进程内起容器与连库共用
_PASSWORD = os.getenv("GOVIO_IT_PASSWORD") or secrets.token_urlsafe(12)
_SAMPLE_SCHEMA = "govio_import_it"

# 容器规格：wslc run -d --name <name> [-p 映射]... [-e 环境变量]... <image>
_CONTAINERS = {
    "mysql": {
        "name": "govio-n1-mysql8",
        "image": "mysql:8",
        "ports": ["13306:3306"],
        "env": [f"MYSQL_ROOT_PASSWORD={_PASSWORD}"],
    },
    "postgres": {
        "name": "govio-n1-pg17",
        "image": "postgres:17",
        "ports": ["15432:5432"],
        "env": [f"POSTGRES_PASSWORD={_PASSWORD}"],
    },
    "trino": {
        "name": "govio-n1-trino483",
        "image": "trino:483",
        "ports": ["18080:8080"],
        "env": [],
    },
}

_MYSQL_DDL = [
    "DROP DATABASE IF EXISTS govio_import_it",
    "CREATE DATABASE govio_import_it CHARACTER SET utf8mb4",
    "CREATE TABLE govio_import_it.users ("
    " id BIGINT PRIMARY KEY COMMENT '用户ID',"
    " name VARCHAR(64) NOT NULL COMMENT '用户名') COMMENT='用户表'",
    "CREATE TABLE govio_import_it.orders ("
    " order_id BIGINT PRIMARY KEY,"
    " amount DECIMAL(10,2) COMMENT '金额')",
]

_PG_DDL = [
    "DROP SCHEMA IF EXISTS govio_import_it CASCADE",
    "CREATE SCHEMA govio_import_it",
    "CREATE TABLE govio_import_it.users (id bigint PRIMARY KEY, name varchar(64))",
    "COMMENT ON TABLE govio_import_it.users IS '用户表'",
    "CREATE TABLE govio_import_it.orders (order_id bigint PRIMARY KEY, amount numeric(10,2))",
]

_TRINO_DDL = [
    "DROP SCHEMA IF EXISTS memory.govio_import_it CASCADE",
    "CREATE SCHEMA memory.govio_import_it",
    "CREATE TABLE memory.govio_import_it.users (id bigint, name varchar)",
    "CREATE TABLE memory.govio_import_it.orders (order_id bigint, amount decimal(10,2))",
]

_CSV_FILES = [
    "Datasource.csv",
    "PhysicalTable.csv",
    "Col.csv",
    "HAS_COLUMN.csv",
    "OWNS.csv",
]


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
def sample_data(containers):
    """在三个真实库重建样例 schema govio_import_it（宿主客户端建，幂等）。"""
    conn = pymysql.connect(
        host="localhost",
        port=13306,
        user="root",
        password=_PASSWORD,
        charset="utf8mb4",
    )
    try:
        with conn.cursor() as cur:
            for ddl in _MYSQL_DDL:
                cur.execute(ddl)
        conn.commit()
    finally:
        conn.close()

    conn = psycopg.connect(
        host="localhost",
        port=15432,
        user="postgres",
        password=_PASSWORD,
        autocommit=True,
    )
    try:
        with conn.cursor() as cur:
            for ddl in _PG_DDL:
                cur.execute(ddl)
    finally:
        conn.close()

    conn = trino_connect(host="localhost", port=18080, user="govio")
    try:
        cur = conn.cursor()
        for ddl in _TRINO_DDL:
            cur.execute(ddl)
    finally:
        conn.close()


def _full_url(source: str) -> str:
    """两步式 meta meta 用的明文连接 URL（--db 语义，手工路径）。"""
    if source == "mysql":
        return f"mysql+pymysql://root:{_PASSWORD}@localhost:13306/{_SAMPLE_SCHEMA}"
    if source == "postgres":
        return f"postgresql+psycopg://postgres:{_PASSWORD}@localhost:15432/postgres"
    return "trino+http://govio@localhost:18080/memory"


def _stub_config(monkeypatch, tmp_path, ds_name: str, url: str) -> None:
    """onboard 同款落盘形态：脱敏 URL + encrypted_password + ladybug 图。"""
    masked, password = crypto.parse_password_from_url(url)
    ds_cfg: dict = {"url": masked}
    if password:
        ds_cfg["encrypted_password"] = crypto.encrypt_value(password)
    config = {
        "graph": {
            "backend": "ladybug",
            "ladybug": {"db_path": str(tmp_path / "assets" / "ontology.lbdb")},
        },
        "datasources": {ds_name: ds_cfg},
    }

    def _stub_config_manager():
        class _Stub:
            def load(self):
                return config

        return _Stub()

    monkeypatch.setattr(meta_commands, "ConfigManager", _stub_config_manager)
    monkeypatch.setattr(meta_graph_ops, "ConfigManager", _stub_config_manager)


def _read_csv(path):
    return sorted(path.read_text(encoding="utf-8").splitlines())


def _meta_args(source: str, db: str, output) -> argparse.Namespace:
    return argparse.Namespace(
        source=source,
        db=db,
        schemas=_SAMPLE_SCHEMA,
        datasource=f"n1_{source}",
        datasources_file=None,
        kundb=None,
        workspace_uuid=None,
        output=str(output),
    )


@pytest.mark.parametrize("source", ["mysql", "postgres", "trino"])
def test_import_schema_one_shot_equals_two_step(
    source, sample_data, tmp_path, monkeypatch
):
    """一步式 import-schema 与手工两步式 meta meta + meta graph 结果等价。"""
    monkeypatch.setattr(crypto, "DEFAULT_KEY_PATH", tmp_path / ".key")
    ds_name = f"n1_{source}"
    url = _full_url(source)
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets2").mkdir()
    _stub_config(monkeypatch, tmp_path, ds_name, url)

    # 一步式：import-schema（脱敏 URL 进程内解密回填）
    out_one = tmp_path / "one"
    cmd_import_schema(
        argparse.Namespace(
            datasource=ds_name,
            schemas=_SAMPLE_SCHEMA,
            output=str(out_one),
            assets_dir=str(tmp_path / "assets"),
            mode="update",
            report=str(tmp_path / "one-report.json"),
            wait=None,
            fail_fast=False,
        )
    )

    # 两步式：meta meta（明文 --db）+ meta graph
    out_two = tmp_path / "two"
    cmd_meta(_meta_args(source, url, out_two))
    cmd_graph(
        argparse.Namespace(
            output=str(out_two),
            mode="update",
            assets_dir=str(tmp_path / "assets2"),
            report=str(tmp_path / "two-report.json"),
            wait=None,
            fail_fast=False,
        )
    )

    # 等价断言：五个 CSV 产物逐行一致、两份校验报告均 pass
    for name in _CSV_FILES:
        one_lines = _read_csv(out_one / name)
        assert one_lines, name
        assert one_lines == _read_csv(out_two / name), name
    for report_path in (tmp_path / "one-report.json", tmp_path / "two-report.json"):
        report = json.loads(report_path.read_text(encoding="utf-8"))
        assert report["summary"]["status"] == "pass"

    tables = _read_csv(out_one / "PhysicalTable.csv")
    joined = "\n".join(tables)
    assert f"{ds_name}.{_SAMPLE_SCHEMA}.users" in joined
    assert f"{ds_name}.{_SAMPLE_SCHEMA}.orders" in joined


# ---------------------------------------------------------------------------
# 特殊字符密码真实库往返（round10 P1 验收）
# ---------------------------------------------------------------------------

# 特殊字符密码运行期生成（GitGuardian：不落明文字面量），覆盖 @ : / # %（正是
# 旧 _attach_password 拼 URL 产出坏 URL 的字符集）；可用
# GOVIO_IT_SPECIAL_PASSWORD 固定复现。非 ASCII 不入真实库用例：pymysql 硬编码
# password.encode("latin1")，非 ASCII 密码在驱动层就无法认证（驱动限制，非
# URL 处理问题）；非 ASCII 的 URL 层往返无损由 tests/test_crypto.py /
# tests/test_onboard.py 打桩用例覆盖。另注意不能复用 GOVIO_IT_PASSWORD
# （那是容器 root 口令，两步式对比用例需把它嵌进 --db 字符串，特殊字符
# 会破坏该形态的解析——这正是 --password 独立存储要解的题）。
_SPECIAL_PASSWORD = os.getenv("GOVIO_IT_SPECIAL_PASSWORD") or (
    secrets.token_urlsafe(6) + "@:#/%" + secrets.token_urlsafe(6)
)


def test_import_schema_and_observe_special_char_password(
    sample_data, tmp_path, monkeypatch
):
    """特殊字符密码真实库往返：onboard --password 独立存储形态 → import-schema + observe 建连。

    覆盖 _attach_password 编码 bug 修复：密码含 @ : / # % 时不再拼进 URL
    字符串，而是独立加密存储（URL 无密码位），建连时经
    crypto.resolve_credential 的 URL.set(password=...) 回填（percent-encoding 由
    SQLAlchemy 处理）。在真实 mysql:8 容器里建特殊字符密码用户，验证
    import-schema 一步式（含图库管线）与 observe execute_sql 两条真实认证链路
    往返无损（非 ASCII 受 pymysql latin1 限制不入真实库用例，见上方注释）。
    """
    monkeypatch.setattr(crypto, "DEFAULT_KEY_PATH", tmp_path / ".key")

    # 在真实 mysql 容器里建特殊字符密码用户（escape 成 SQL 字面量，密码不进 argv）
    admin = pymysql.connect(
        host="localhost", port=13306, user="root", password=_PASSWORD
    )
    try:
        with admin.cursor() as cur:
            cur.execute("DROP USER IF EXISTS 'govio_p1'@'%'")
            cur.execute(
                "CREATE USER 'govio_p1'@'%' IDENTIFIED BY "
                + admin.escape(_SPECIAL_PASSWORD)
            )
            cur.execute(f"GRANT SELECT ON {_SAMPLE_SCHEMA}.* TO 'govio_p1'@'%'")
            # 插入一行供 observe 查询断言（users 表由 sample_data 建，无行）
            cur.execute(
                f"INSERT IGNORE INTO {_SAMPLE_SCHEMA}.users (id, name) "
                "VALUES (999, 'p1_special')"
            )
        admin.commit()
    finally:
        admin.close()

    # onboard --password 独立存储形态：URL 无密码位 + 独立密文
    ds_name = "n1_mysql_special"
    url_no_pw = f"mysql+pymysql://govio_p1@localhost:13306/{_SAMPLE_SCHEMA}"
    ds_cfg = {
        "url": url_no_pw,
        "encrypted_password": crypto.encrypt_value(_SPECIAL_PASSWORD),
    }
    config = {
        "graph": {
            "backend": "ladybug",
            "ladybug": {"db_path": str(tmp_path / "assets" / "ontology.lbdb")},
        },
        "datasources": {ds_name: ds_cfg},
    }

    def _stub_config_manager():
        class _Stub:
            def load(self):
                return config

        return _Stub()

    monkeypatch.setattr(meta_commands, "ConfigManager", _stub_config_manager)
    monkeypatch.setattr(meta_graph_ops, "ConfigManager", _stub_config_manager)

    # import-schema 一步式：resolve_credential 解密回填 → 真实认证 → CSV + 图 + 报告
    (tmp_path / "assets").mkdir()
    out = tmp_path / "out"
    cmd_import_schema(
        argparse.Namespace(
            datasource=ds_name,
            schemas=_SAMPLE_SCHEMA,
            output=str(out),
            assets_dir=str(tmp_path / "assets"),
            mode="update",
            report=str(tmp_path / "report.json"),
            wait=None,
            fail_fast=False,
        )
    )
    assert (out / "PhysicalTable.csv").exists()
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["summary"]["status"] == "pass"
    assert f"{ds_name}.{_SAMPLE_SCHEMA}.users" in "\n".join(
        _read_csv(out / "PhysicalTable.csv")
    )

    # observe 链：同一存储形态经 DatabaseManager.execute_sql 建连（URL 对象非字符串）
    manager = DatabaseManager(
        {
            ds_name: DataSourceConfig(
                url=url_no_pw,
                encrypted_password=ds_cfg["encrypted_password"],
            )
        }
    )
    df = manager.execute_sql(
        ds_name, f"SELECT count(*) AS n FROM {_SAMPLE_SCHEMA}.users"
    )
    assert int(df["n"].iloc[0]) >= 1
