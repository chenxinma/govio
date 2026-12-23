"""数据源密码加密工具

使用 Fernet 对称加密保护配置文件中的数据库密码。
密钥存储在 ~/.govio/.key，仅当前用户可读。

凭据单点（round10 P1）：「URL→脱敏+加密」收敛为 extract_and_encrypt，
「解密→回填建连」收敛为 resolve_credential（返回 SQLAlchemy URL 对象，
str/repr 自动打码、percent-encoding 由 SQLAlchemy 处理，明文密码不再进入
任何 URL 字符串）。make_url 用函数内导入，避免模块级新增 sqlalchemy 依赖、
不破坏 import-linter 基座层契约。
"""

from __future__ import annotations

import logging
import os
import re
import stat
import urllib.parse
from pathlib import Path
from typing import TYPE_CHECKING

from cryptography.fernet import Fernet, InvalidToken

if TYPE_CHECKING:
    from sqlalchemy.engine import URL

logger = logging.getLogger(__name__)

# 默认密钥路径
DEFAULT_KEY_PATH = Path.home() / ".govio" / ".key"

# URL 中密码的正则：匹配 scheme://user:password@host 部分
# 密码可能包含 @，因此使用贪婪匹配到最后一个 @
_URL_PASSWORD_RE = re.compile(r"^([^:]+://[^:]+:)(.*)(@[^@]+)$")

# 文本内嵌 URL 的 userinfo 密码段正则（scheme://user:password@）：整体打码兜底
# 密码段不含 @ / / / 空白；密码内含原始 @ 的形态由 mask_password 的字面替换覆盖
_URL_USERINFO_RE = re.compile(r"([A-Za-z][A-Za-z0-9+.\-]*://[^/\s:@]+:)([^@/\s]*)")

# URL 密码打码标记（parse_password_from_url / mask_password 同款打码口径）
MASK_PLACEHOLDER = "***"


def get_or_create_key(key_path: Path | None = None) -> bytes:
    """获取或生成 Fernet 密钥

    Args:
        key_path: 密钥文件路径，默认 ~/.govio/.key

    Returns:
        bytes: Fernet 密钥
    """
    key_path = key_path or DEFAULT_KEY_PATH

    if key_path.exists():
        return key_path.read_bytes().strip()

    # 生成新密钥
    key = Fernet.generate_key()
    key_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.write_bytes(key)

    # 仅当前用户可读写 (0o600)
    os.chmod(key_path, stat.S_IRUSR | stat.S_IWUSR)

    logger.info("已生成加密密钥: %s", key_path)
    return key


def encrypt_value(plaintext: str, key_path: Path | None = None) -> str:
    """加密字符串

    Args:
        plaintext: 明文
        key_path: 密钥文件路径

    Returns:
        str: Fernet 加密后的字符串
    """
    key = get_or_create_key(key_path)
    f = Fernet(key)
    return f.encrypt(plaintext.encode("utf-8")).decode("utf-8")


def decrypt_value(ciphertext: str, key_path: Path | None = None) -> str:
    """解密字符串

    Args:
        ciphertext: Fernet 密文
        key_path: 密钥文件路径

    Returns:
        str: 解密后的明文

    Raises:
        ValueError: 密文无效或密钥不匹配
    """
    key = get_or_create_key(key_path)
    f = Fernet(key)
    try:
        return f.decrypt(ciphertext.encode("utf-8")).decode("utf-8")
    except InvalidToken:
        raise ValueError("解密失败：密文无效或密钥不匹配") from None


def parse_password_from_url(url: str) -> tuple[str, str | None]:
    """从 URL 中解析出密码

    Args:
        url: 数据库连接 URL，如 mysql+pymysql://user:pass@host/db

    Returns:
        tuple: (脱敏URL, 密码)。无密码时返回 (原URL, None)
    """
    match = _URL_PASSWORD_RE.match(url)
    if not match:
        return url, None

    prefix, password, suffix = match.group(1), match.group(2), match.group(3)
    masked_url = f"{prefix}{MASK_PLACEHOLDER}{suffix}"
    return masked_url, password


def mask_password(text: str, password: str | None) -> str:
    """把文本中出现的明文密码替换为 ***（报错脱敏）

    打码口径与 parse_password_from_url 一致（`***`）。凭据纪律要求一切报错
    （含异常堆栈）不得出现明文密码，调用方在打印/抛出前用本函数清洗文本。

    两层防护（PR #32 评审风险 2：驱动/SQLAlchemy 报错里的密码可能是编码形态）：

    1. 字面替换兜底：密码原样、urllib.parse.quote 后、urllib.parse.unquote 后
       三种形态（配置存 p%40ss 时报错里常见解码形态 p@ss，反之亦然）；
    2. URL userinfo 段整体正则打码为主：文本中任何 scheme://user:<密码>@ 的
       密码段一律打码，不依赖密码的字面形态。

    Args:
        text: 待脱敏文本（异常消息、URL 等）
        password: 明文密码（None/空串时原样返回）

    Returns:
        str: 脱敏后的文本
    """
    if not password:
        return text
    masked = text
    forms = {
        password,
        urllib.parse.quote(password, safe=""),
        urllib.parse.unquote(password),
    }
    for form in sorted((f for f in forms if f), key=len, reverse=True):
        masked = masked.replace(form, MASK_PLACEHOLDER)
    return _URL_USERINFO_RE.sub(rf"\1{MASK_PLACEHOLDER}", masked)


def extract_and_encrypt(url: str) -> dict[str, str]:
    """从 URL 提取密码并加密，返回落盘存储字段（凭据「提取加密」单点）。

    ConfigManager 迁移（cli/config.py::_migrate_passwords）与 onboard 写入
    （cli/onboard.py::_encrypt_url_password）共用本函数，消除两处重复实现。

    Args:
        url: 原始连接 URL（可能含明文密码）

    Returns:
        dict: ``{"url": 脱敏URL}``；URL 含密码时追加 ``"encrypted_password": 密文``。
        无密码时只含 ``url`` 键（值为原 URL）。
    """
    masked_url, password = parse_password_from_url(url)
    result: dict[str, str] = {"url": masked_url}
    if password:
        result["encrypted_password"] = encrypt_value(password)
    return result


def resolve_credential(
    ds_name: str, url: str, encrypted_password: str | None
) -> tuple[URL, str | None]:
    """把数据源凭据解析为 SQLAlchemy URL 对象（凭据「解密回填」单点）。

    吸收 cli/meta/commands.py::_resolve_connection_url 的全部边界，并与
    observe_data/config.py::DataSourceConfig.sqlalchemy_url 共用同一单点，
    消除「解密+回填」的两份实现。返回 URL 对象而非明文 URL 字符串：
    str()/repr() 自动打码（***）、percent-encoding 由 SQLAlchemy 处理，
    明文密码不再进入任何 URL 字符串（特殊字符密码往返无损）。

    边界处理：

    - URL 已带明文密码（手工配置未脱敏）：直接使用，不重复回填；
    - 脱敏 URL（密码位为 ***）缺 encrypted_password：可读报错；
    - 解密失败（密钥不匹配 / 密文损坏）：可读报错，不回显密文/密码；
    - 无密码位且无 encrypted_password（如 trino trust 认证）：URL 原样、密码 None；
    - URL 不合法（make_url 解析失败）：脱敏可读报错，不抛堆栈、不带未脱敏 URL。

    凭据纪律（docs/tasks/N1-import-schema-all-sources/FRD.md §4）：明文密码只
    存在于返回的 URL 对象（进程内存，str/repr 自动打码）与返回的明文密码值中，
    不得进入 argv / stdout / stderr / 日志 / 异常堆栈；报错一律脱敏。

    Args:
        ds_name: 数据源名（仅用于报错消息；空串时产出无名的通用报错，供
            observe 侧 DatabaseManager 用真实数据源名再包一层）
        url: config.datasources 中的连接 URL（可能已脱敏或含明文密码）
        encrypted_password: Fernet 加密的密码（若有）

    Returns:
        tuple: (SQLAlchemy URL 对象, 明文密码或 None)。URL 对象 str/repr 自动打码

    Raises:
        ValueError: 脱敏 URL 缺 encrypted_password、解密失败或 URL 不合法
            （可读一行式报错，不回显密文/密码）
    """
    from sqlalchemy.engine import make_url

    label = f"数据源 '{ds_name}'" if ds_name else "数据源"
    _, url_password = parse_password_from_url(url)

    def _to_url(raw: str) -> URL:
        """字符串 → URL 对象；解析失败抛脱敏可读报错（不带未脱敏 URL/堆栈）。"""
        try:
            return make_url(raw)
        except Exception as e:
            # from None：不保留 sqlalchemy 原始异常链（其消息含未脱敏 URL）
            reason = mask_password(" ".join(str(e).split()), url_password)
            masked = parse_password_from_url(raw)[0]
            raise ValueError(
                mask_password(
                    f"{label}连接 URL 不合法: {masked}（{reason}）", url_password
                )
            ) from None

    if url_password and url_password != MASK_PLACEHOLDER:
        # URL 已带明文密码（手工配置未脱敏）：直接使用，不重复回填
        url_obj = _to_url(url)
        return url_obj, url_obj.password
    if not encrypted_password:
        if url_password:
            # 脱敏 URL（密码位为 ***）但缺少 encrypted_password
            raise ValueError(
                f"{label}的 URL 密码已脱敏但缺少 encrypted_password，"
                "请重新运行 onboard --add-datasource --overwrite 配置凭据"
            )
        # 无密码位且无密文（如 trino trust 认证）：URL 原样返回
        return _to_url(url), None
    try:
        password = decrypt_value(encrypted_password)
    except ValueError:
        raise ValueError(
            f"{label}凭据解密失败（密钥不匹配或密文损坏），"
            "请重新运行 onboard --add-datasource --overwrite 配置凭据"
        ) from None
    # 脱敏 URL 回填：URL.set(password=...) 取代 *** 位（percent-encoding 由
    # SQLAlchemy 处理）；URL 无密码位时同样把密码补进 userinfo
    return _to_url(url).set(password=password), password


def is_encrypted(value: str) -> bool:
    """判断字符串是否为 Fernet 密文

    Args:
        value: 待检测字符串

    Returns:
        bool: 是否为合法的 Fernet 密文格式
    """
    if not value:
        return False
    try:
        return value.startswith("gAAAAA") and len(value) > 50
    except Exception:
        return False
