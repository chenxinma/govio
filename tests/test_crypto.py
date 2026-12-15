"""govio.crypto 密码解析 / 回填 / 打码测试（PR #32 评审补测 2）。

覆盖 parse_password_from_url / reconstruct_url 往返与 mask_password 的
三形态字面替换（原样 / urllib.parse.quote / urllib.parse.unquote）+ URL
userinfo 段整体正则打码：密码含 @ / : / / 或百分号编码时，驱动/SQLAlchemy
报错里出现任一形态都不得泄漏明文（PR #32 评审风险 2）。

测试密码运行期拼接生成（GitGuardian 安全门：不落明文字面量）。
"""

import secrets
import urllib.parse

import pytest

from govio.crypto import (
    MASK_PLACEHOLDER,
    mask_password,
    parse_password_from_url,
    reconstruct_url,
)

_BASE = secrets.token_urlsafe(6)

# 运行期拼接的特殊字符密码：含 @（userinfo 分隔符）/ : / / 与百分号编码形态
PASSWORDS = [
    f"{_BASE}@{_BASE}",
    f"{_BASE}:{_BASE}",
    f"{_BASE}/{_BASE}",
    f"{_BASE}%40{_BASE}",
]


def _url(password: str) -> str:
    return f"mysql+pymysql://root:{password}@db.example.com:3306/appdb"


@pytest.mark.parametrize("password", PASSWORDS)
def test_parse_and_reconstruct_round_trip(password):
    """parse_password_from_url → reconstruct_url 往返不改密码原样，脱敏位恒为 ***。"""
    url = _url(password)
    masked, parsed = parse_password_from_url(url)
    assert parsed == password
    assert password not in masked
    assert masked == "mysql+pymysql://root:***@db.example.com:3306/appdb"
    assert reconstruct_url(masked, parsed) == url


@pytest.mark.parametrize("password", PASSWORDS)
def test_mask_password_covers_literal_quote_unquote_forms(password):
    """字面替换兜底覆盖原样 / quote / unquote 三形态（PR #32 评审风险 2）。"""
    forms = {
        password,
        urllib.parse.quote(password, safe=""),
        urllib.parse.unquote(password),
    }
    text = "；".join(f"driver error shows {form} here" for form in forms)
    masked = mask_password(text, password)
    for form in forms:
        if form:
            assert form not in masked, form
    assert MASK_PLACEHOLDER in masked


def test_mask_password_encoded_and_decoded_password_forms():
    """配置存百分号编码密码（p%40ss 形态）时，报错里的解码形态（p@ss）同样打码；反向亦然。"""
    raw = f"{_BASE}@{_BASE}"
    encoded = urllib.parse.quote(raw, safe="")
    decoded = urllib.parse.unquote(encoded)
    for text in (f"bad login {encoded}", f"bad login {decoded}"):
        masked = mask_password(text, raw)
        assert encoded not in masked
        assert decoded not in masked


@pytest.mark.parametrize("password", PASSWORDS)
def test_mask_password_masks_url_userinfo_regardless_of_form(password):
    """URL userinfo 段整体正则打码为主：密码形态不在字面兜底集合里也打码。"""
    other = f"{_BASE}other{_BASE}"
    text = f"connect failed: mysql+pymysql://root:{other}@db.example.com:3306/appdb"
    masked = mask_password(text, password)
    assert other not in masked
    assert "root:***@db.example.com" in masked


def test_mask_password_without_password_returns_text():
    """无密码时原样返回（None / 空串）。"""
    assert mask_password("plain text", None) == "plain text"
    assert mask_password("plain text", "") == "plain text"
