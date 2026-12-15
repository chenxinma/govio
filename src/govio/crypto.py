"""数据源密码加密工具

使用 Fernet 对称加密保护配置文件中的数据库密码。
密钥存储在 ~/.govio/.key，仅当前用户可读。
"""

import logging
import os
import re
import stat
import urllib.parse
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken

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


def reconstruct_url(masked_url: str, password: str) -> str:
    """将密码还原回脱敏 URL

    Args:
        masked_url: 脱敏后的 URL（密码位置为 ***）
        password: 原始密码

    Returns:
        str: 完整 URL
    """
    match = _URL_PASSWORD_RE.match(masked_url)
    if not match:
        return masked_url

    prefix, _, suffix = match.group(1), match.group(2), match.group(3)
    return f"{prefix}{password}{suffix}"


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
