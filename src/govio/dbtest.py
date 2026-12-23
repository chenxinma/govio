"""数据库连接测试标准化（基座层，round10 P2）

配置前验证数据库连通性的标准功能：``test_connection(url, password=None,
connect_args=None, timeout=10)`` 建连实测 ``SELECT 1``，返回结构化
``ConnectionTestResult(ok, message)``，不抛异常。三处复用：
``onboard --test-datasource``（只测不落盘）、onboard 交互流（添加数据源后即测）、
``DatabaseManager.ping``（已落盘数据源程序化测试）。

方言口径（尽力而为，均在 message 中如实标注）：

- SQLAlchemy 源（mysql/postgres/trino）：``create_engine(URL 对象)`` 建连 +
  ``SELECT 1`` 探测；scheme 归一复用 ``observe_data.core.database.
  _resolve_sqlalchemy_target``（函数内导入避免模块级循环依赖——database.py
  的 ping 反过来 import 本模块）。
- ``duckdb://`` 不走 SQLAlchemy：文件/目录存在性校验 + ``read_only`` 打开 +
  ``SELECT 1``（与 ``DatabaseManager._ensure`` 的 duckdb 分支口径一致：
  目录模式为内存连接 + file_search_path）；路径不存在 / 被外部进程占用分别
  给出可读报错（锁冲突经 ``errors.translate_lock_error`` 转译，未命中锁文案
  兼容表时回退引擎原始消息——如 Windows 跨进程占用的「另一个程序正在使用此文件」）。
- 连接超时按方言尽力注入：mysql（pymysql）/ postgres（psycopg3）用
  ``connect_timeout``（秒）；trino 探测驱动 ``Connection`` 签名注入
  ``request_timeout``（回退 ``timeout``，签名探测失败则不注入）。trino 超时为
  **单请求口径**：HTTP 客户端（urllib3）对连接失败内部重试，不可达主机总耗时
  可达 ≈timeout×3（默认 10s → 最长 ~30s；实测 timeout=3 耗时 9.97s）。注入被
  驱动拒绝（TypeError）时移除超时键重试，并在 message 如实标注（重试建连
  成功才声称「实际以无超时连接」，避免用户非法 connect_args 同样抛 TypeError
  时误归因超时注入）。用户显式 connect_args 同名键优先，不被覆盖。trino
  方言 connect() 惰性（HTTP 无握手），主机不可达 / 认证失败在探测请求时才
  抛错——按异常类型归入「连不上」而非「探测语句失败」。
- 报错区分「连不上」与「连上但探测语句失败」（有连接权但无 SELECT 权的受限
  账号属后者）；异常经 ``mask_password`` 收敛为一行可读消息，不抛堆栈、
  不含明文密码。

凭据纪律（docs/tasks/N1-import-schema-all-sources/FRD.md §4）：明文密码只存在
于进程内 URL 对象与 password 参数，一切出参消息脱敏（URL 对象 str/render 自动
打码 + mask_password 兜底）。

sqlalchemy / duckdb / trino 均函数内导入（与 crypto.py 同口径：基座层不新增
模块级第三方依赖，不破坏 import-linter 契约）。
"""

from __future__ import annotations

import contextlib
import inspect
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from govio.crypto import mask_password, parse_password_from_url
from govio.dburl import normalize_scheme, scheme_to_source
from govio.errors import translate_lock_error

if TYPE_CHECKING:
    from sqlalchemy.engine import URL

# 默认连接超时（秒）
DEFAULT_TIMEOUT = 10

# duckdb:// 字符串 URL 前缀（路径直取口径与 DatabaseManager._ensure 一致）
_DUCKDB_PREFIX = "duckdb://"

# SQLAlchemy 报错尾缀「(Background on this error at: https://sqlalche.me/…)」纯噪音，剥除
_SQLA_BG_RE = re.compile(r"\s*\(Background on this error at: [^)]*\)")

# trino 方言 connect() 惰性：以下异常虽在探测阶段抛出，但属连接级失败，归「连不上」
_TRINO_CONNECTION_ERRORS = frozenset({"TrinoConnectionError", "TrinoAuthError"})


@dataclass(frozen=True)
class ConnectionTestResult:
    """连接测试结构化结果

    Attributes:
        ok: 连接可用且 SELECT 1 探测通过
        message: 一行可读消息（已脱敏；失败时不含明文密码与异常堆栈）
    """

    ok: bool
    message: str


def test_connection(
    url: str | URL,
    password: str | None = None,
    connect_args: dict[str, Any] | None = None,
    timeout: int = DEFAULT_TIMEOUT,
) -> ConnectionTestResult:
    """测试数据库连通性（建连 + SELECT 1 探测），不抛异常

    Args:
        url: 连接 URL——字符串（``mysql+pymysql://u:p@h/db``、``duckdb://路径``）
            或 SQLAlchemy URL 对象（str/repr 自动打码）
        password: 明文密码（优先于 URL 内嵌密码；用于回填与报错脱敏）
        connect_args: 额外连接参数（透传驱动；用户显式配置优先于超时注入）
        timeout: 连接超时秒数（按方言尽力注入，口径见模块 docstring）

    Returns:
        ConnectionTestResult: ok + 一行脱敏消息（「连不上」/「连上但探测语句
        失败」分类；URL 不合法、类型不支持同样收敛为 ok=False）
    """
    extra_args = dict(connect_args or {})

    # duckdb 字符串分支：路径直取，不走 SQLAlchemy（也不解析为 URL 对象——
    # Windows 盘符路径经 make_url 会被误拆 host/database）
    if isinstance(url, str) and url.lower().startswith(_DUCKDB_PREFIX):
        return _test_duckdb(url[len(_DUCKDB_PREFIX) :], extra_args)

    url_obj, plaintext, failure = _resolve_url(url, password)
    if failure is not None:
        return failure
    assert url_obj is not None  # failure 为 None 时必有 URL 对象（收窄类型）

    source = scheme_to_source(normalize_scheme(url_obj.drivername))
    if source is None:
        return ConnectionTestResult(
            False,
            f"连不上: 不支持的数据源类型 {url_obj.drivername}"
            "（支持 duckdb/mysql/postgres/trino）",
        )
    if source == "duckdb":
        # URL 对象形态的 duckdb（如 ping 解密后传入）：duckdb URL 无密码位，渲染后取路径。
        # 仅三斜杠形态（duckdb:///C:/… 或 duckdb:////tmp/…）可往返；Windows 盘符前的
        # 首斜杠 Path 不识别，剥除（字符串入参不经过 make_url，不受此限）
        rendered = url_obj.render_as_string(hide_password=True)
        path = rendered.partition("://")[2]
        if re.match(r"^/[A-Za-z]:", path):
            path = path[1:]
        return _test_duckdb(path, extra_args)

    return _test_sqlalchemy(url_obj, plaintext, extra_args, timeout, source)


def _resolve_url(
    url: str | URL, password: str | None
) -> tuple[URL | None, str | None, ConnectionTestResult | None]:
    """入参归一：字符串 → URL 对象，password 参数优先回填

    Returns:
        tuple: (URL 对象, 明文密码, 失败结果)。失败时前两项为 None
    """
    from sqlalchemy.engine import make_url

    if isinstance(url, str):
        _, url_password = parse_password_from_url(url)
        try:
            url_obj = make_url(url)
        except Exception as e:
            # make_url 报错可能内嵌原始 URL（含明文密码）：脱敏 + 只展示打码 URL
            masked_url = parse_password_from_url(url)[0]
            return (
                None,
                None,
                ConnectionTestResult(
                    False,
                    f"连不上: 连接 URL 不合法: {masked_url}"
                    f"（{_one_line(mask_password(str(e), url_password))}）",
                ),
            )
    else:
        url_obj = url
        url_password = url_obj.password
    if password:
        url_obj = url_obj.set(password=password)
    return url_obj, password or url_password, None


def _test_sqlalchemy(
    url_obj: URL,
    plaintext: str | None,
    extra_args: dict[str, Any],
    timeout: int,
    source: str,
) -> ConnectionTestResult:
    """SQLAlchemy 源（mysql/postgres/trino）建连 + SELECT 1 探测

    Args:
        source: dburl.scheme_to_source 归一后的源类型（mysql/postgres/trino，
            postgresql 已归一为 postgres），超时注入按它分发
    """
    from sqlalchemy import create_engine, text

    # 函数内导入避免模块级循环依赖（database.py 的 ping import 本模块）
    from govio.observe_data.core.database import _resolve_sqlalchemy_target

    sa_url, driver_args = _resolve_sqlalchemy_target(url_obj)
    args = {**driver_args, **extra_args}
    injected_key = _inject_timeout(source, args, timeout)

    masked_url = sa_url.render_as_string(hide_password=True)
    note = ""
    engine = None
    try:
        try:
            engine = create_engine(sa_url, connect_args=args)
            conn = engine.connect()
        except TypeError:
            # 驱动拒绝 connect_args（多为注入的超时参数名不匹配）：移除超时键重试。
            # note 此时只陈述「被拒绝、已移除重试」事实，重试真建连后才升级为
            # 「实际以无超时连接」——用户非法 connect_args 同样抛 TypeError，
            # 不能把失败误归因超时注入（评审 M4）
            if injected_key is None:
                raise
            note = f"（超时参数 {injected_key} 被驱动拒绝，已移除后重试）"
            args.pop(injected_key, None)
            # 旧 engine 替换前即弃（PR #40 评审 minor 3：与「每次测试独立建连
            # 即弃」纪律一致）：TypeError 可能来自 create_engine 本身（engine
            # 构造失败为 None）或 engine.connect()（已构造，须 dispose）
            _dispose_quietly(engine)
            engine = None
            engine = create_engine(sa_url, connect_args=args)
            conn = engine.connect()
    except Exception as e:
        # 建连失败：已构造的 engine 同样即弃（重试路径二次失败时新 engine
        # 可能已构造而 connect 未成）
        _dispose_quietly(engine)
        return ConnectionTestResult(
            False, f"连不上: {_reason(e, plaintext)}（URL: {masked_url}）{note}"
        )
    if note:
        # 移除超时键后建连成功：事实成立，升级为无超时连接口径
        note = f"（超时参数 {injected_key} 被驱动拒绝，实际以无超时连接）"
    try:
        try:
            conn.execute(text("SELECT 1"))
        except Exception as e:
            # trino 方言 connect() 惰性：连接级失败（不可达/认证）在探测时才抛出
            category = (
                "连不上" if _is_trino_connection_level(e) else "连上但探测语句失败"
            )
            return ConnectionTestResult(
                False,
                f"{category}: {_reason(e, plaintext)}（URL: {masked_url}）{note}",
            )
        return ConnectionTestResult(
            True, f"连接成功: {masked_url}（SELECT 1 通过）{note}"
        )
    finally:
        conn.close()
        engine.dispose()


def _inject_timeout(source: str, args: dict[str, Any], timeout: int) -> str | None:
    """按方言尽力注入连接超时，返回注入的键名（未注入返回 None）

    mysql（pymysql）/ postgres（psycopg3，含 postgresql 归一形态）均支持
    ``connect_timeout``（秒）；trino 探测驱动 ``Connection`` 签名注入
    ``request_timeout``（旧版回退 ``timeout``），签名探测失败则不注入
    （尽力而为，口径见模块 docstring）。用户显式 connect_args 同名键优先，
    不被覆盖。

    Args:
        source: scheme_to_source 归一后的源类型（mysql/postgres/trino）
        args: 待注入的 connect_args（原地修改）
        timeout: 连接超时秒数
    """
    if source in ("mysql", "postgres"):
        if "connect_timeout" not in args:
            args["connect_timeout"] = int(timeout)
            return "connect_timeout"
        return None
    if source == "trino":
        try:
            from trino.dbapi import Connection as TrinoConnection

            params = inspect.signature(TrinoConnection.__init__).parameters
        except Exception:  # 驱动未安装 / 签名不可探测：尽力而为，不注入
            return None
        for key in ("request_timeout", "timeout"):
            if key in params:
                if key not in args:
                    args[key] = float(timeout)
                    return key
                return None
    return None


def _test_duckdb(db_path: str, extra_args: dict[str, Any]) -> ConnectionTestResult:
    """duckdb:// 单独路径：存在性校验 + read_only 打开 + SELECT 1

    与 DatabaseManager._ensure 的 duckdb 分支口径一致：目录为内存连接 +
    file_search_path，文件为 read_only 打开；connect_args 对 duckdb 无效
    （_ensure 同样忽略），不参与建连。
    """
    import duckdb

    if not db_path:
        return ConnectionTestResult(
            False, "连不上: duckdb URL 缺少路径（形如 duckdb:///path/to/x.duckdb）"
        )
    path = Path(db_path)
    if not path.exists():
        return ConnectionTestResult(False, f"连不上: duckdb 路径不存在: {db_path}")
    try:
        if path.is_dir():
            conn = duckdb.connect(":memory:")
            conn.execute(f"SET file_search_path = '{db_path}'")
        else:
            conn = duckdb.connect(database=db_path, read_only=True)
    except Exception as e:
        # 锁冲突转译（POSIX/文案命中时给统一处理指引）；未命中兼容表（如 Windows
        # 跨进程「另一个程序正在使用此文件」）回退引擎原始消息，同样可读
        lock_err = translate_lock_error(e, resource=db_path, resource_kind="duckdb")
        reason = _one_line(lock_err if lock_err is not None else e)
        return ConnectionTestResult(
            False, f"连不上: duckdb 打开失败: {reason}（路径: {db_path}）"
        )
    try:
        conn.execute("SELECT 1")
    except Exception as e:
        return ConnectionTestResult(
            False, f"连上但探测语句失败: {_one_line(e)}（路径: {db_path}）"
        )
    finally:
        conn.close()
    return ConnectionTestResult(True, f"连接成功: duckdb {db_path}（SELECT 1 通过）")


def _is_trino_connection_level(exc: BaseException) -> bool:
    """判断探测阶段异常是否为 trino 连接级失败（不可达/认证）

    sqlalchemy 把驱动异常包进 ``OperationalError.orig``；按异常类型名匹配
    （TrinoConnectionError / TrinoAuthError），不硬依赖 trino 包导入。
    """
    candidates = (exc, getattr(exc, "orig", None), exc.__cause__, exc.__context__)
    return any(type(c).__name__ in _TRINO_CONNECTION_ERRORS for c in candidates if c)


def _reason(exc: BaseException, plaintext: str | None) -> str:
    """异常 → 一行脱敏可读原因（剥 SQLAlchemy 背景链接尾缀）"""
    return _one_line(mask_password(str(exc), plaintext))


def _dispose_quietly(engine: Any) -> None:
    """engine 兜底即弃（PR #40 评审 minor 3：用完即弃纪律的防御性收尾）

    engine 可能因构造失败为 None；dispose 异常不得掩盖主错误（连接测试的
    失败原因）。
    """
    if engine is not None:
        with contextlib.suppress(Exception):
            engine.dispose()


def _one_line(exc_or_text: Any) -> str:
    """任意异常/文本 → 一行（剥背景链接尾缀，空白折叠为单空格）"""
    return " ".join(_SQLA_BG_RE.sub("", str(exc_or_text)).split())
