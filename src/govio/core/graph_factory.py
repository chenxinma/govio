from typing import Any

from ..graph import FalkorDBGraph, LadybugGraph, NetworkXGraph


class GraphFactory:
    """图对象工厂，根据配置创建不同的图对象"""

    @staticmethod
    def create(
        config: dict[str, Any], *, read_only: bool = True
    ) -> NetworkXGraph | FalkorDBGraph | LadybugGraph:
        """根据配置创建图对象

        并发契约：默认只读打开（Ladybug 多进程读合法）。唯一写路径
        `meta graph` 的 loader 不经本工厂，显式需要写时才传 read_only=False。

        Args:
            config: 配置字典
            read_only: 是否只读打开（仅 Ladybug 有语义；默认 True）

        Returns:
            NetworkXGraph / FalkorDBGraph / LadybugGraph 实例

        Raises:
            ValueError: 配置缺少必需字段或不支持的 backend 类型
            FileNotFoundError: GML 文件不存在 (NetworkX)
        """
        if "backend" not in config:
            raise ValueError("配置缺少 'backend' 字段")

        backend = config["backend"]

        if backend == "networkx":
            if "networkx" not in config:
                raise ValueError("NetworkX backend 需要 'networkx' 配置")
            if "gml_path" not in config["networkx"]:
                raise ValueError("NetworkX 配置缺少 'gml_path' 字段")

            gml_path = config["networkx"]["gml_path"]
            return NetworkXGraph(gml_path)

        if backend == "falkordb":
            if "falkordb" not in config:
                raise ValueError("FalkorDB backend 需要 'falkordb' 配置")

            falkordb_config = config["falkordb"]
            required_fields = ["host", "port", "graph"]
            for field in required_fields:
                if field not in falkordb_config:
                    raise ValueError(f"FalkorDB 配置缺少 '{field}' 字段")

            return FalkorDBGraph(
                graph=falkordb_config["graph"],
                host=falkordb_config.get("host", "localhost"),
                port=falkordb_config.get("port", 6379),
            )

        if backend == "ladybug":
            if "ladybug" not in config:
                raise ValueError("Ladybug backend 需要 'ladybug' 配置")
            ladybug_config = config["ladybug"]
            if "db_path" not in ladybug_config:
                raise ValueError("Ladybug 配置缺少 'db_path' 字段")

            return LadybugGraph(
                ladybug_config["db_path"],
                buffer_pool_size=ladybug_config.get(
                    "buffer_pool_size", 256 * 1024 * 1024
                ),
                max_db_size=ladybug_config.get("max_db_size", 1 * 1024 * 1024 * 1024),
                read_only=read_only,
            )

        raise ValueError(f"不支持的 backend: {backend}")
