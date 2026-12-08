import csv
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

from govio import FalkorDBGraph, LadybugGraph
from govio.core.assets_generator import AssetsGenerator
from govio.graph.ladybug_loader import import_csv_to_ladybug


def test_assets_generator_falkordb_names():
    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir) / "assets"
        output_dir.mkdir()

        mock_graph = MagicMock(spec=FalkorDBGraph)
        mock_graph.schema = "## FalkorDB schema:\n节点：[]\n关联: []\n"

        mock_graph.query = MagicMock()
        mock_graph.query.side_effect = [
            [["数据源1", "DS1"]],
            [["SCHEMA.TABLE1", "表1"]],
            [["COL1", "字段1"]],
        ]

        generator = AssetsGenerator(mock_graph, output_dir)
        generator.generate_all()

        assert (output_dir / "schema.md").exists()
        names_dir = output_dir / "names"
        assert names_dir.exists()
        ds_file = names_dir / "数据源1_DS1.md"
        assert ds_file.exists()


def test_assets_generator_falkordb_names_without_datasource():
    """无 Datasource 节点时，按 database/schema 聚合生成名称索引。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir) / "assets"
        output_dir.mkdir()

        mock_graph = MagicMock(spec=FalkorDBGraph)
        mock_graph.schema = "## FalkorDB schema:\n节点：[]\n关联: []\n"

        mock_graph.query = MagicMock()
        mock_graph.query.side_effect = [
            [],  # 无 Datasource 节点
            [["", "dbo"]],  # database_name / schema 列表
            [["dbo.T1", "T1"]],  # 表列表
            [["id", "ID"]],  # 字段列表
        ]

        generator = AssetsGenerator(mock_graph, output_dir)
        generator.generate_all()

        assert (output_dir / "schema.md").exists()
        names_dir = output_dir / "names"
        assert names_dir.exists()

        fallback_file = names_dir / "default_dbo_names.md"
        assert fallback_file.exists()

        content = fallback_file.read_text(encoding="utf-8")
        assert "# dbo.T1 T1" in content
        assert "- id ID" in content


def test_assets_generator_ladybug_names():
    """Ladybug 真实 Cypher 路径：generate_names 不应触发保留字解析错误。

    回归测试：Cypher 变量名 table 在 Ladybug 中是保留字（TABLE），
    曾导致 'Generated Cypher Statement is not valid' 解析失败。
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        csv_dir = Path(tmpdir) / "csv"
        csv_dir.mkdir()
        db_path = str(Path(tmpdir) / "ontology.lbdb")

        def _write(name, header, rows):
            with open(csv_dir / name, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(header)
                w.writerows(rows)

        _write(
            "PhysicalTable.csv",
            [":ID(PhysicalTable)", "full_table_name", "name"],
            [["PT1", "db.dbo.T1", "T1"]],
        )
        _write(
            "Col.csv",
            [":ID(Col)", "column_name", "name", "full_table_name", "order_no"],
            [["CO1", "id", "ID", "db.dbo.T1", "1"]],
        )
        _write(
            "Datasource.csv",
            [":ID(Datasource)", "datasource_name", "comment"],
            [["DS1", "AEP", "销售系统"]],
        )
        _write(
            "HAS_COLUMN.csv",
            [":START_ID(PhysicalTable)", ":END_ID(Col)"],
            [["PT1", "CO1"]],
        )
        _write(
            "OWNS.csv",
            [":START_ID(Datasource)", ":END_ID(PhysicalTable)"],
            [["DS1", "PT1"]],
        )

        import_csv_to_ladybug(csv_dir, db_path)

        graph = LadybugGraph(db_path, read_only=True)
        output_dir = Path(tmpdir) / "assets"
        output_dir.mkdir()

        generator = AssetsGenerator(graph, output_dir)
        generator.generate_all()

        assert (output_dir / "schema.md").exists()
        names_dir = output_dir / "names"
        app_file = names_dir / "销售系统_AEP.md"
        assert app_file.exists()

        content = app_file.read_text(encoding="utf-8")
        assert "db.dbo.T1" in content
        assert "- id ID" in content
