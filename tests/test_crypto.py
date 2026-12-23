"""govio.crypto 密码解析 / 凭据单点 / 打码测试。

覆盖：
1. parse_password_from_url 脱敏（提取方向，用户输入即字符串）
2. extract_and_encrypt（凭据「提取加密」单点）：URL → 脱敏 + 加密，解密往返无损
3. resolve_credential（凭据「解密回填」单点）：返回 SQLAlchemy URL 对象，
   特殊字符密码（@ : / # % 及非 ASCII）往返无损；三个可读报错分支；
   str/repr 自动打码、URL 解析异常自动脱敏
4. mask_password 三形态字面替换（原样 / quote / unquote）+ URL userinfo 段正则打码

reconstruct_url 已随 round10 P1 删除（回填方向被 URL.set(password=...) 取代），
原往返用例改为 extract_and_encrypt + resolve_credential 组合验证。
测试密码运行期拼接生成（GitGuardian 安全门：不落明文字面量）。
"""

import secrets
import urllib.parse

import pytest
from sqlalchemy.engine import URL

from govio import crypto
from govio.crypto import (
    MASK_PLACEHOLDER,
    decrypt_value,
    encrypt_value,
    extract_and_encrypt,
    mask_password,
    parse_password_from_url,
    resolve_credential,
)

_BASE = secrets.token_urlsafe(6)

# 运行期拼接的特殊字符密码：含 @（userinfo 分隔符）/ : / / 与百分号编码形态
PASSWORDS = [
    f"{_BASE}@{_BASE}",
    f"{_BASE}:{_BASE}",
    f"{_BASE}/{_BASE}",
    f"{_BASE}%40{_BASE}",
]

# 往返测试密码：覆盖 @ : / # % 及非 ASCII（运行期生成，不落明文字面量）
_ROUND_TRIP_PASSWORDS = [
    f"{_BASE}@{_BASE}",
    f"{_BASE}:{_BASE}",
    f"{_BASE}/{_BASE}",
    f"{_BASE}#{_BASE}",
    f"{_BASE}%{_BASE}",
    f"{_BASE}中文密码{_BASE}",
]


def _url(password: str) -> str:
    return f"mysql+pymysql://root:{password}@db.example.com:3306/appdb"


@pytest.fixture
def fake_key(tmp_path, monkeypatch):
    """真实 Fernet 密钥落 tmp（不触碰 ~/.govio/.key）。"""
    monkeypatch.setattr(crypto, "DEFAULT_KEY_PATH", tmp_path / ".key")
    return tmp_path / ".key"


# ---------------------------------------------------------------------------
# parse_password_from_url（提取方向，保留）
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("password", PASSWORDS)
def test_parse_password_from_url_masks(password):
    """parse_password_from_url 返回 (脱敏URL, 密码原样)，脱敏位恒为 ***。"""
    url = _url(password)
    masked, parsed = parse_password_from_url(url)
    assert parsed == password
    assert password not in masked
    assert masked == "mysql+pymysql://root:***@db.example.com:3306/appdb"


# ---------------------------------------------------------------------------
# extract_and_encrypt（凭据「提取加密」单点）
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("password", _ROUND_TRIP_PASSWORDS)
def test_extract_and_encrypt_round_trip(fake_key, password):
    """URL → 脱敏 + 加密；解密还原密码原样（特殊字符 / 非 ASCII 无损）。"""
    fields = extract_and_encrypt(_url(password))
    assert fields["url"] == "mysql+pymysql://root:***@db.example.com:3306/appdb"
    assert password not in fields["url"]
    assert "encrypted_password" in fields
    assert decrypt_value(fields["encrypted_password"]) == password


def test_extract_and_encrypt_without_password(fake_key):
    """URL 无密码：只返回脱敏 url（原 URL），无 encrypted_password 键。"""
    url = "trino://analyst@h:8080/catalog"
    assert extract_and_encrypt(url) == {"url": url}


# ---------------------------------------------------------------------------
# resolve_credential（凭据「解密回填」单点，返回 URL 对象）
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("password", _ROUND_TRIP_PASSWORDS)
def test_resolve_credential_backfills_masked_url(fake_key, password):
    """脱敏 URL + encrypted_password → URL 对象，密码往返无损，str/repr 自动打码。"""
    enc = encrypt_value(password)
    url_obj, secret = resolve_credential(
        "mydb", "mysql+pymysql://root:***@h:3306/db", enc
    )
    assert isinstance(url_obj, URL)
    assert secret == password
    assert url_obj.password == password
    # str/repr 自动打码：明文密码不进任何 URL 字符串
    assert password not in str(url_obj)
    assert password not in repr(url_obj)
    assert MASK_PLACEHOLDER in str(url_obj)


@pytest.mark.parametrize("password", _ROUND_TRIP_PASSWORDS)
def test_resolve_credential_onboard_url_round_trip(fake_key, password):
    """端到端：extract_and_encrypt（onboard --url 落盘）→ resolve_credential 回填往返无损。"""
    fields = extract_and_encrypt(_url(password))
    url_obj, secret = resolve_credential(
        "mydb", fields["url"], fields["encrypted_password"]
    )
    assert secret == password
    assert url_obj.password == password
    assert url_obj.host == "db.example.com"
    assert url_obj.port == 3306
    assert url_obj.database == "appdb"


@pytest.mark.parametrize("password", _ROUND_TRIP_PASSWORDS)
def test_resolve_credential_backfills_passwordless_url(fake_key, password):
    """onboard --password 独立存储形态：URL 无密码位 + encrypted_password → URL.set 回填。

    锁定 URL.set(password=...) 与旧正则回填对「URL 无 userinfo 密码段」边缘形态的
    语义差异：新实现把密码补进 userinfo（旧 reconstruct_url 原样返回、不回填）。
    """
    enc = encrypt_value(password)
    url_obj, secret = resolve_credential("mydb", "mysql+pymysql://root@h:3306/db", enc)
    assert secret == password
    assert url_obj.password == password
    assert url_obj.username == "root"
    assert password not in str(url_obj)


def test_resolve_credential_plaintext_url_used_directly(fake_key):
    """URL 已带明文密码：直接使用（忽略 encrypted_password），返回 URL 对象。"""
    url_obj, secret = resolve_credential(
        "mydb", "mysql+pymysql://root:plain-pw@h:3306/db", encrypt_value("other")
    )
    assert secret == "plain-pw"
    assert url_obj.password == "plain-pw"


def test_resolve_credential_plaintext_percent_encoded_returns_decoded(fake_key):
    """PR #39 评审 Finding 2 钉住：明文直用分支返回 percent-decoded 形态。

    旧 _resolve_connection_url 返回 parse_password_from_url 的原样字符串
    （配置写 p%40ss 即返回 p%40ss）；resolve_credential 返回 URL.password
    （p@ss）——解码形态才是交给驱动的真实密码，owner 判定方向正确，
    本例钉住该语义变化（与 docs/specs/config.md 解析规则 1 同步）。
    """
    raw = secrets.token_urlsafe(6) + "@" + secrets.token_urlsafe(4)
    encoded = urllib.parse.quote(raw, safe="")  # @ → %40 等编码形态
    assert encoded != raw
    url = f"mysql+pymysql://root:{encoded}@h:3306/db"
    url_obj, secret = resolve_credential("mydb", url, None)
    assert secret == raw  # 返回解码后的真密码
    assert secret != encoded  # 不再返回原样编码串（旧行为）
    assert url_obj.password == raw
    assert raw not in str(url_obj)  # str 仍自动打码


def test_resolve_credential_without_credentials_returns_url(fake_key):
    """无密码位且无 encrypted_password（trust 认证）：URL 原样返回、密码 None。"""
    url_obj, secret = resolve_credential("mydb", "trino://analyst@h:8080/catalog", None)
    assert secret is None
    assert url_obj.password is None
    assert url_obj.drivername == "trino"


def test_resolve_credential_masked_without_encrypted_password_errors(fake_key):
    """可读报错分支：脱敏 URL 缺 encrypted_password。"""
    with pytest.raises(ValueError, match="encrypted_password"):
        resolve_credential("mydb", "mysql+pymysql://root:***@h:3306/db", None)


def test_resolve_credential_decrypt_failure_errors(fake_key, tmp_path, monkeypatch):
    """可读报错分支：解密失败（密钥不匹配），不回显密文/密码。"""
    monkeypatch.setattr(crypto, "DEFAULT_KEY_PATH", tmp_path / "key-a")
    enc = encrypt_value("secret-pw")
    monkeypatch.setattr(crypto, "DEFAULT_KEY_PATH", tmp_path / "key-b")
    with pytest.raises(ValueError, match="解密失败"):
        resolve_credential("mydb", "mysql+pymysql://root:***@h:3306/db", enc)


def test_resolve_credential_malformed_url_masks_and_breaks_chain(fake_key):
    """URL 不合法 → 可读脱敏报错、不抛堆栈、异常链 from None（不带未脱敏 URL）。"""
    secret = secrets.token_urlsafe(8)
    bad = f"mysql+pymysql://root:{secret}@h:notaport/db"
    with pytest.raises(ValueError) as exc_info:
        resolve_credential("mydb", bad, None)
    msg = str(exc_info.value)
    assert "不合法" in msg
    assert secret not in msg
    assert MASK_PLACEHOLDER in msg
    assert exc_info.value.__cause__ is None
    assert exc_info.value.__suppress_context__ is True


def test_resolve_credential_empty_ds_name_message(fake_key):
    """ds_name 为空（observe 侧 DataSourceConfig 无名）时产出无名通用报错。"""
    with pytest.raises(ValueError) as exc_info:
        resolve_credential("", "mysql+pymysql://root:***@h:3306/db", None)
    assert "数据源的 URL 密码已脱敏" in str(exc_info.value)


# ---------------------------------------------------------------------------
# mask_password（三形态字面替换 + userinfo 正则打码，保留）
# ---------------------------------------------------------------------------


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
