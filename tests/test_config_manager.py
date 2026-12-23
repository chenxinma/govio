import secrets
import tempfile
from pathlib import Path

import pytest
import yaml

from govio import crypto
from govio.cli.config import ConfigManager


def test_config_manager_save_and_load():
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.yaml"
        manager = ConfigManager(config_path)

        # 新格式配置不会被迁移
        config = {"graph": {"backend": "ladybug", "ladybug": {"db_path": "test.lbdb"}}}

        manager.save(config)
        assert config_path.exists()

        loaded = manager.load()
        assert loaded == config


def test_config_manager_exists():
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.yaml"
        manager = ConfigManager(config_path)

        assert not manager.exists()

        config = {"backend": "ladybug", "ladybug": {"db_path": "test.lbdb"}}
        manager.save(config)

        assert manager.exists()


def test_config_manager_validate_ladybug():
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.yaml"
        manager = ConfigManager(config_path)

        valid_config = {
            "graph": {"backend": "ladybug", "ladybug": {"db_path": "test.lbdb"}}
        }

        assert manager.validate(valid_config) is True

        invalid_config = {"graph": {"backend": "ladybug", "ladybug": {}}}

        with pytest.raises(ValueError):
            manager.validate(invalid_config)


def test_config_manager_validate_falkordb():
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.yaml"
        manager = ConfigManager(config_path)

        valid_config = {
            "graph": {
                "backend": "falkordb",
                "falkordb": {"host": "localhost", "port": 6379, "graph": "ontology"},
            },
        }

        assert manager.validate(valid_config) is True

        invalid_config = {
            "graph": {"backend": "falkordb", "falkordb": {"host": "localhost"}}
        }

        with pytest.raises(ValueError):
            manager.validate(invalid_config)


def test_config_manager_load_missing_file():
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "nonexistent.yaml"
        manager = ConfigManager(config_path)

        with pytest.raises(FileNotFoundError):
            manager.load()


def test_config_manager_validate_unsupported_backend():
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.yaml"
        manager = ConfigManager(config_path)

        invalid_config = {"graph": {"backend": "unsupported"}}

        with pytest.raises(ValueError, match="不支持的 backend"):
            manager.validate(invalid_config)


def test_config_manager_validate_missing_backend():
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.yaml"
        manager = ConfigManager(config_path)

        invalid_config = {}

        with pytest.raises(ValueError, match="配置缺少 'graph' 字段"):
            manager.validate(invalid_config)


def test_new_config_not_migrated():
    """新格式配置不应被迁移"""
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.yaml"
        manager = ConfigManager(config_path)

        new_config = {
            "metadata": {"kundb": "mysql://host/db", "csv_dir": "/tmp/csv"},
            "graph": {"backend": "ladybug", "ladybug": {"db_path": "test.lbdb"}},
        }
        manager.save(new_config)

        loaded = manager.load()
        assert loaded == new_config


def test_validate_new_structure():
    """验证新嵌套结构"""
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.yaml"
        manager = ConfigManager(config_path)

        valid_config = {
            "graph": {"backend": "ladybug", "ladybug": {"db_path": "test.lbdb"}},
        }
        assert manager.validate(valid_config) is True

        invalid_config = {
            "graph": {"backend": "ladybug"},  # 缺少 ladybug 配置
        }
        with pytest.raises(ValueError):
            manager.validate(invalid_config)


# ---------------------------------------------------------------------------
# 明文密码迁移（_migrate_passwords 直接覆盖，round10 P1 评审 Finding 3）
# ---------------------------------------------------------------------------


class TestPasswordMigration:
    """ConfigManager._migrate_passwords 直接覆盖（已收敛到 crypto.extract_and_encrypt 单点）。

    迁移语义与备份行为同 main：只改写「URL 含明文密码且尚无 encrypted_password」
    的条目；迁移前生成 config.yaml.bak（迁移前原文）。测试密码运行期生成
    （GitGuardian：不落明文字面量），加密走真实 Fernet（密钥落 tmp）。
    """

    @pytest.fixture
    def manager(self, tmp_path, monkeypatch):
        monkeypatch.setattr(crypto, "DEFAULT_KEY_PATH", tmp_path / ".key")
        return ConfigManager(tmp_path / ".govio" / "config.yaml")

    def _write(self, manager: ConfigManager, datasources: dict) -> str:
        manager.config_path.parent.mkdir(parents=True, exist_ok=True)
        text = yaml.dump({"datasources": datasources}, allow_unicode=True)
        manager.config_path.write_text(text, encoding="utf-8")
        return text

    def test_migrate_masks_url_encrypts_and_backs_up(self, manager):
        """明文密码 config.yaml → url 脱敏 + encrypted_password 落盘 + .yaml.bak 备份。"""
        secret = secrets.token_urlsafe(8) + "@" + secrets.token_urlsafe(4)
        original = self._write(
            manager,
            {"prod": {"url": f"mysql+pymysql://user:{secret}@host:3306/db"}},
        )

        loaded = manager.load()

        ds = loaded["datasources"]["prod"]
        assert ds["url"] == "mysql+pymysql://user:***@host:3306/db"
        assert crypto.decrypt_value(ds["encrypted_password"]) == secret

        # 落盘文件同步迁移：URL 脱敏、不含明文密码
        on_disk_text = manager.config_path.read_text(encoding="utf-8")
        assert "mysql+pymysql://user:***@host:3306/db" in on_disk_text
        assert secret not in on_disk_text

        # 备份生成且内容为迁移前原文（备份保留原始形态属备份语义）
        bak = manager.config_path.with_suffix(".yaml.bak")
        assert bak.exists()
        assert bak.read_text(encoding="utf-8") == original

    def test_migrate_preserves_existing_encrypted_password(self, manager):
        """已有 encrypted_password 的条目不被覆写（守卫语义与 main 一致）。"""
        secret_plain = secrets.token_urlsafe(8)
        secret_kept = secrets.token_urlsafe(8)
        kept_cipher = crypto.encrypt_value(secret_kept)
        weird_url = f"mysql+pymysql://u2:{secrets.token_urlsafe(8)}@h2:3306/db2"
        self._write(
            manager,
            {
                # 明文条目：触发迁移
                "plain": {"url": f"mysql+pymysql://u:{secret_plain}@h:3306/db"},
                # 已脱敏 + 已有密文：原样保留
                "masked": {
                    "url": "postgresql://pg:***@h:5432/db",
                    "encrypted_password": kept_cipher,
                },
                # 已有密文但 URL 仍含明文：main 存量守卫语义——整个条目跳过
                # （密文不覆写、URL 不改写），P1 收敛到 extract_and_encrypt 后行为不变
                "weird": {
                    "url": weird_url,
                    "encrypted_password": kept_cipher,
                },
            },
        )

        loaded = manager.load()
        datasources = loaded["datasources"]

        assert datasources["plain"]["url"] == "mysql+pymysql://u:***@h:3306/db"
        assert (
            crypto.decrypt_value(datasources["plain"]["encrypted_password"])
            == secret_plain
        )
        # 已有密文的两条目：密文逐字节不变，URL 不被改写
        assert datasources["masked"]["encrypted_password"] == kept_cipher
        assert datasources["masked"]["url"] == "postgresql://pg:***@h:5432/db"
        assert datasources["weird"]["encrypted_password"] == kept_cipher
        assert datasources["weird"]["url"] == weird_url
