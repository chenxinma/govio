"""全局测试夹具。

仓储路径注入（round8 A4）：`GOVIO_HOME` 指向 per-test tmp，`MetadataRepository`
缺省路径隔离，测试不污染真实 `~/.govio/`。
"""

import pytest


@pytest.fixture(autouse=True)
def _isolated_govio_home(tmp_path, monkeypatch):
    """GOVIO_HOME -> tmp_path（仓储 meta.sqlite3 落 tmp，逐用例隔离）。"""
    monkeypatch.setenv("GOVIO_HOME", str(tmp_path))
