import pytest

from govio.core.graph_factory import GraphFactory


@pytest.mark.skip(reason="FalkorDB not available in test environment")
def test_create_falkordb_graph_mock():
    config = {
        "backend": "falkordb",
        "falkordb": {"host": "localhost", "port": 6379, "graph": "test_graph"},
    }

    # 无 FalkorDB 服务时可能抛 redis 连接错误等任意异常，占位用例仅断言失败
    with pytest.raises(Exception):  # noqa: B017
        GraphFactory.create(config)


def test_create_unsupported_backend():
    config = {"backend": "unsupported"}

    with pytest.raises(ValueError, match="不支持的 backend"):
        GraphFactory.create(config)


def test_create_missing_backend():
    config = {}

    with pytest.raises(ValueError, match="配置缺少 'backend' 字段"):
        GraphFactory.create(config)


def test_create_falkordb_missing_config():
    config = {"backend": "falkordb"}

    with pytest.raises(ValueError, match="FalkorDB backend 需要 'falkordb' 配置"):
        GraphFactory.create(config)


def test_create_falkordb_missing_field():
    config = {"backend": "falkordb", "falkordb": {"host": "localhost"}}

    with pytest.raises(ValueError, match="FalkorDB 配置缺少 'port' 字段"):
        GraphFactory.create(config)


def test_create_falkordb_passes_validated_fields(monkeypatch):
    """FalkorDB 三项必填配置原样传给构造器。"""
    import govio.core.graph_factory as graph_factory

    seen = {}

    class StubFalkorDBGraph:
        def __init__(self, **kwargs):
            seen.update(kwargs)

    monkeypatch.setattr(graph_factory, "FalkorDBGraph", StubFalkorDBGraph)
    config = {
        "backend": "falkordb",
        "falkordb": {"host": "db.internal", "port": 6380, "graph": "governed"},
    }

    result = GraphFactory.create(config)

    assert isinstance(result, StubFalkorDBGraph)
    assert seen == {"graph": "governed", "host": "db.internal", "port": 6380}
