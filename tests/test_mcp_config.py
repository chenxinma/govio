"""测试数据源配置类型（DataSourceConfig）

load_config / Config（JSON 读取器历史遗留）已随 round10 P1 删除（owner 决策 2）：
生产链路 cli/observe.py 走 ConfigManager YAML + get_db_manager() 逐条转
DataSourceConfig，JSON 读取器零调用。本文件改为覆盖 DataSourceConfig 字段与
sqlalchemy_url 属性（返回 URL 对象、密码回填、str 自动打码、可读报错）。
"""

import secrets

import pytest
from sqlalchemy.engine import URL

from govio import crypto
from govio.observe_data.config import DataSourceConfig


@pytest.fixture
def fake_key(tmp_path, monkeypatch):
    """真实 Fernet 密钥落 tmp（不触碰 ~/.govio/.key）。"""
    monkeypatch.setattr(crypto, "DEFAULT_KEY_PATH", tmp_path / ".key")
    return tmp_path / ".key"


def test_datasource_config_with_url():
    config = DataSourceConfig(url="mysql+pymysql://user:pass@localhost:3306/testdb")
    assert config.url == "mysql+pymysql://user:pass@localhost:3306/testdb"
    assert config.connect_args == {}


def test_datasource_config_with_connect_args():
    config = DataSourceConfig(
        url="trino://user:pass@host:8080/db", connect_args={"http_scheme": "https"}
    )
    assert config.url == "trino://user:pass@host:8080/db"
    assert config.connect_args == {"http_scheme": "https"}


def test_sqlalchemy_url_plaintext_direct_construction():
    """明文 URL 直构（tests 既有用法）→ URL 对象，密码保留、str 自动打码。"""
    config = DataSourceConfig(url="mysql+pymysql://user:pass@localhost:3306/testdb")
    url_obj = config.sqlalchemy_url
    assert isinstance(url_obj, URL)
    assert url_obj.password == "pass"
    assert url_obj.drivername == "mysql+pymysql"
    assert url_obj.host == "localhost"
    assert "pass" not in str(url_obj)  # str/repr 自动打码


def test_sqlalchemy_url_backfills_encrypted_password(fake_key):
    """脱敏 URL + encrypted_password（onboard 落盘形态）→ 解密回填进 URL 对象。"""
    secret = secrets.token_urlsafe(8) + "@" + secrets.token_urlsafe(4)
    config = DataSourceConfig(
        url="mysql+pymysql://user:***@localhost:3306/testdb",
        encrypted_password=crypto.encrypt_value(secret),
    )
    url_obj = config.sqlalchemy_url
    assert url_obj.password == secret
    assert secret not in str(url_obj)
    assert secret not in repr(url_obj)


def test_sqlalchemy_url_masked_without_encrypted_password_raises():
    """脱敏 URL 缺 encrypted_password → 可读 ValueError（修复旧「静默返回 *** URL」缺陷）。"""
    config = DataSourceConfig(url="mysql+pymysql://user:***@localhost:3306/testdb")
    with pytest.raises(ValueError, match="encrypted_password"):
        _ = config.sqlalchemy_url  # 属性访问触发解析（B018：需赋值）


def test_sqlalchemy_url_without_credentials():
    """无密码位且无密文（trust 认证）→ URL 对象密码为 None。"""
    config = DataSourceConfig(url="trino://analyst@host:8080/catalog")
    url_obj = config.sqlalchemy_url
    assert url_obj.password is None
    assert url_obj.drivername == "trino"
