"""graphmodel 元模型单点声明测试。

覆盖：
1. 声明形状锁定：6 节点 9 边、前缀/业务键、A.3 增量分类键表、CSV 表头格式
2. CSV 解析器表头容错与解析等价性（容错输入 vs 规范输入）
3. data-model.md 生成器（--check 绿/红）
"""

import pandas as pd
import pytest

from govio import graphmodel
from govio.graphmodel import (
    EDGE_SPECS,
    NODE_SPECS,
    edge_csv_files,
    edge_end_header,
    edge_start_header,
    integer_attr_names,
    main,
    node_csv_files,
    node_id_header,
    node_prefixes,
    parse_edge_csv,
    parse_node_csv,
    render_data_model,
)

# ---------------------------------------------------------------------------
# 声明形状（迁移基准 + round8 A.3 表）
# ---------------------------------------------------------------------------


def test_declares_six_node_types_with_prefix_and_business_key():
    assert [s.node_type for s in NODE_SPECS] == [
        "PhysicalTable",
        "Col",
        "Datasource",
        "Standard",
        "Metric",
        "Dimension",
    ]
    assert node_prefixes() == {
        "PhysicalTable": "PT",
        "Col": "CO",
        "Datasource": "DS",
        "Standard": "ST",
        "Metric": "ME",
        "Dimension": "DI",
    }
    assert {s.node_type: s.business_key for s in NODE_SPECS} == {
        "PhysicalTable": "full_table_name",
        "Col": "column",
        "Datasource": "datasource_name",
        "Standard": "standard_id",
        "Metric": "code",
        "Dimension": "code",
    }


def test_declares_nine_edge_types_with_endpoints():
    assert [(e.edge_type, e.source, e.target) for e in EDGE_SPECS] == [
        ("HAS_COLUMN", "PhysicalTable", "Col"),
        ("OWNS", "Datasource", "PhysicalTable"),
        ("COMPLIES_WITH", "Col", "Standard"),
        ("RELATES_TO", "PhysicalTable", "PhysicalTable"),
        ("USES_TABLE", "Metric", "PhysicalTable"),
        ("REFERS_COLUMN", "Metric", "Col"),
        ("DERIVED_FROM", "Metric", "Metric"),
        ("DIMENSION_USED", "Metric", "Dimension"),
        ("SUPERSEDES", "Metric", "Metric"),
    ]


def test_diff_keys_match_a3_wave_table():
    """A.3 分类 diff 键表（与 A5 共用）逐项锁定。"""
    node_keys = {s.node_type: s.diff_key for s in NODE_SPECS}
    assert node_keys["Datasource"] == ("datasource_name",)
    assert node_keys["PhysicalTable"] == ("full_table_name",)
    assert node_keys["Col"] == ("column",)
    assert node_keys["Standard"] == ("standard_id",)
    assert node_keys["Metric"] == ("code", "version", "effective_from")
    assert node_keys["Dimension"] == ("code",)
    edge_keys = {e.edge_type: e.diff_key for e in EDGE_SPECS}
    assert edge_keys["COMPLIES_WITH"] == ("source", "target")  # ≡ (column, standard_id)
    assert edge_keys["RELATES_TO"] == ("source", "target", "relationship_type")
    # 其余边（含 Wave1 的 HAS_COLUMN/OWNS）回退端点对
    for edge_type in (
        "HAS_COLUMN",
        "OWNS",
        "USES_TABLE",
        "REFERS_COLUMN",
        "DERIVED_FROM",
        "DIMENSION_USED",
        "SUPERSEDES",
    ):
        assert edge_keys[edge_type] == ("source", "target")


def test_integer_attr_names_matches_csv_convention():
    assert integer_attr_names() == ["size", "precision", "scale", "order_no"]


def test_csv_file_naming_convention():
    assert node_csv_files() == {
        "PhysicalTable.csv": "PhysicalTable",
        "Col.csv": "Col",
        "Datasource.csv": "Datasource",
        "Standard.csv": "Standard",
        "Metric.csv": "Metric",
        "Dimension.csv": "Dimension",
    }
    assert edge_csv_files() == {
        "HAS_COLUMN.csv": "HAS_COLUMN",
        "OWNS.csv": "OWNS",
        "COMPLIES_WITH.csv": "COMPLIES_WITH",
        "RELATES_TO.csv": "RELATES_TO",
        "USES_TABLE.csv": "USES_TABLE",
        "REFERS_COLUMN.csv": "REFERS_COLUMN",
        "DERIVED_FROM.csv": "DERIVED_FROM",
        "DIMENSION_USED.csv": "DIMENSION_USED",
        "SUPERSEDES.csv": "SUPERSEDES",
    }


def test_header_formats_derive_from_specs():
    assert node_id_header("PhysicalTable") == ":ID(PhysicalTable)"
    assert edge_start_header("HAS_COLUMN") == ":START_ID(PhysicalTable)"
    assert edge_end_header("HAS_COLUMN") == ":END_ID(Col)"
    assert edge_start_header("RELATES_TO") == ":START_ID(PhysicalTable)"
    with pytest.raises(ValueError, match="未知节点类型"):
        node_id_header("Unknown")
    with pytest.raises(ValueError, match="未知边类型"):
        edge_start_header("Unknown")


# ---------------------------------------------------------------------------
# CSV 解析器（表头容错收编）
# ---------------------------------------------------------------------------


def _write(path, df: pd.DataFrame) -> str:
    df.to_csv(path, index=False)
    return str(path)


def test_parse_node_csv_standard(tmp_path):
    path = _write(
        tmp_path / "Col.csv",
        pd.DataFrame(
            {
                ":ID(Col)": ["CO1"],
                "column": ["ds.s.t.c"],
                "name": ["C"],
                "size": ["0"],
            }
        ),
    )
    parsed = parse_node_csv(path)
    assert parsed.node_type == "Col"
    assert parsed.id_col == ":ID(Col)"
    assert parsed.prop_cols == ("column", "name", "size")
    assert list(parsed.df.columns) == [":ID(Col)", "column", "name", "size"]


def test_parse_node_csv_tolerates_id_not_first_and_stays_equivalent(tmp_path):
    """ID 列不在首列时重排兜底，解析结果与规范输入等价。"""
    canonical = _write(
        tmp_path / "Col.csv",
        pd.DataFrame(
            {
                ":ID(Col)": ["CO1", "CO2"],
                "column": ["ds.s.t.c1", "ds.s.t.c2"],
                "name": ["C1", "C2"],
            }
        ),
    )
    legacy = _write(
        tmp_path / "legacy.csv",
        pd.DataFrame(
            {
                "column": ["ds.s.t.c1", "ds.s.t.c2"],
                ":ID(Col)": ["CO1", "CO2"],
                "name": ["C1", "C2"],
            }
        ),
    )
    p_std = parse_node_csv(canonical)
    p_legacy = parse_node_csv(legacy)
    assert p_legacy.id_col == p_std.id_col
    assert set(p_legacy.prop_cols) == set(p_std.prop_cols)
    pd.testing.assert_frame_equal(
        p_legacy.df.set_index(":ID(Col)"),
        p_std.df.set_index(":ID(Col)"),
    )


def test_parse_node_csv_missing_id_col_raises(tmp_path):
    path = _write(tmp_path / "Col.csv", pd.DataFrame({"id": ["X1"], "name": ["bad"]}))
    with pytest.raises(ValueError, match="节点表表头不符合规范"):
        parse_node_csv(path)


def test_parse_edge_csv_standard(tmp_path):
    path = _write(
        tmp_path / "RELATES_TO.csv",
        pd.DataFrame(
            {
                ":START_ID(PhysicalTable)": ["PT1"],
                ":END_ID(PhysicalTable)": ["PT2"],
                "relationship_type": ["many_to_one"],
                "description": ["外键"],
                "source_columns": ["id"],
                "target_columns": ["id"],
            }
        ),
    )
    parsed = parse_edge_csv(path)
    assert parsed.source_type == "PhysicalTable"
    assert parsed.target_type == "PhysicalTable"
    assert parsed.start_col == ":START_ID(PhysicalTable)"
    assert parsed.end_col == ":END_ID(PhysicalTable)"
    assert parsed.prop_cols == (
        "relationship_type",
        "description",
        "source_columns",
        "target_columns",
    )


def test_parse_edge_csv_tolerates_endpoint_position_and_drops_stray(tmp_path, capsys):
    """端点列不在最前时重排兜底、全空杂散列丢弃并告警，结果与规范输入等价。"""
    canonical = _write(
        tmp_path / "RELATES_TO.csv",
        pd.DataFrame(
            {
                ":START_ID(PhysicalTable)": ["PT1", "PT2"],
                ":END_ID(PhysicalTable)": ["PT2", "PT1"],
                "relationship_type": ["many_to_one", "one_to_many"],
            }
        ),
    )
    legacy = _write(
        tmp_path / "legacy.csv",
        pd.DataFrame(
            {
                "source": ["", ""],
                "target": ["", ""],
                ":END_ID(PhysicalTable)": ["PT2", "PT1"],
                "relationship_type": ["many_to_one", "one_to_many"],
                ":START_ID(PhysicalTable)": ["PT1", "PT2"],
            }
        ),
    )
    p_legacy = parse_edge_csv(legacy)
    assert "杂散/空列 ['source', 'target'] 已丢弃" in capsys.readouterr().err
    p_std = parse_edge_csv(canonical)
    assert set(p_legacy.prop_cols) == set(p_std.prop_cols)
    pd.testing.assert_frame_equal(
        p_legacy.df.set_index([p_legacy.start_col, p_legacy.end_col]),
        p_std.df.set_index([p_std.start_col, p_std.end_col]),
    )


def test_parse_edge_csv_missing_endpoint_cols_raises(tmp_path):
    path = _write(
        tmp_path / "BAD.csv",
        pd.DataFrame({"start": ["PT1"], "end": ["PT2"]}),
    )
    with pytest.raises(ValueError, match="边表表头不符合规范"):
        parse_edge_csv(path)


# ---------------------------------------------------------------------------
# data-model.md 生成器
# ---------------------------------------------------------------------------


def test_checked_in_data_model_matches_generator():
    """入仓 docs/specs/data-model.md 无漂移（CI --check 的测试化）。"""
    assert main(["--check"]) == 0


def test_check_mode_red_on_drift(tmp_path):
    drifted = tmp_path / "data-model.md"
    drifted.write_text(render_data_model() + "\n手工改动\n", encoding="utf-8")
    assert main(["--check", str(drifted)]) == 1


def test_write_mode_regenerates(tmp_path):
    target = tmp_path / "data-model.md"
    assert main([str(target)]) == 0
    assert target.read_text(encoding="utf-8") == render_data_model()
    assert main(["--check", str(target)]) == 0


def test_render_driven_by_specs():
    """表格渲染来自 NODE_SPECS / EDGE_SPECS（声明即文档）。"""
    rendered = render_data_model()
    assert "| Col | `CO` | `column` | `COE5F6G7H8` |" in rendered
    assert (
        "| RELATES_TO | PhysicalTable | PhysicalTable | "
        "`relationship_type`, `description`, `source_columns`, `target_columns` |"
    ) in rendered
    assert "`size`/`precision`/`scale`/`order_no`" in rendered


def test_render_is_importable_without_govio_dependencies():
    """graphmodel 只依赖 stdlib + pandas（import-linter 根级共享模块约束）。"""
    import ast
    from pathlib import Path

    tree = ast.parse(Path(graphmodel.__file__).read_text(encoding="utf-8"))
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    assert roots <= {"argparse", "difflib", "sys", "dataclasses", "pathlib", "pandas"}


# ---------------------------------------------------------------------------
# 单点传播（验收 1：新增属性只改 graphmodel.py 一处即全链路生效）
# ---------------------------------------------------------------------------


def test_new_attr_propagates_from_single_declaration(tmp_path, monkeypatch):
    """向元模型注入一个新属性声明后，文档/必填校验/数值口径全链路生效。"""
    from dataclasses import replace

    from govio.metadata.import_report import run_validation_checks
    from govio.metadata.repository import read_csv_dir

    col_spec = next(s for s in NODE_SPECS if s.node_type == "Col")
    extended = replace(
        col_spec,
        attrs=(
            *col_spec.attrs,
            graphmodel.Attr("comment"),
            graphmodel.Attr("rank", "int"),
        ),
        required=(*col_spec.required, "comment"),
    )
    monkeypatch.setattr(
        graphmodel,
        "NODE_SPECS",
        tuple(extended if s.node_type == "Col" else s for s in NODE_SPECS),
    )

    # (a) data-model.md 的 Key Attributes 随声明更新
    assert (
        "| Col | `column`, `column_name`, `name`, `full_table_name`, `data_type`, "
        "`dtype`, `size`, `precision`, `scale`, `order_no`, `comment`, `rank` |"
    ) in render_data_model()
    # (b) 必填校验随声明生效（comment 为空报 missing_required）
    pd.DataFrame(
        {
            ":ID(Col)": ["CO1"],
            "column": ["ds.s.t.c"],
            "name": ["C"],
            "comment": [""],
        }
    ).to_csv(tmp_path / "Col.csv", index=False)
    checks = {c["name"]: c for c in run_validation_checks(read_csv_dir(tmp_path))}
    assert checks["missing_required"]["status"] == "fail"
    assert any("comment 为空" in e for e in checks["missing_required"]["examples"])
    # (c) int 类型声明进入数值属性口径（loader INT64 / CSV 整数文本）
    assert "rank" in integer_attr_names()


def test_serde_passes_through_new_attr_columns(tmp_path):
    """序列化/解析对属性列开放：新增列自动进出 CSV（无需改解析器/序列化器）。"""
    from govio.metadata.node_id import assign_node_ids, write_node_csv

    df = pd.DataFrame(
        {"full_table_name": ["dm.t"], "name": ["T"], "comment": ["新列值"]}
    )
    assign_node_ids(df, "PhysicalTable", "full_table_name")
    write_node_csv(df, tmp_path / "PhysicalTable.csv", "PhysicalTable")
    parsed = parse_node_csv(tmp_path / "PhysicalTable.csv")
    assert "comment" in parsed.prop_cols
    assert parsed.df["comment"].tolist() == ["新列值"]


def test_required_check_tolerates_missing_column(tmp_path):
    """必填属性缺列不报（历史裁剪 CSV 兼容），仅列存在时检非空。"""
    from govio.metadata.import_report import run_validation_checks
    from govio.metadata.repository import read_csv_dir

    pd.DataFrame({":ID(Col)": ["CO1"], "column": ["ds.s.t.c"]}).to_csv(
        tmp_path / "Col.csv", index=False
    )
    checks = {c["name"]: c for c in run_validation_checks(read_csv_dir(tmp_path))}
    assert checks["missing_required"]["status"] == "pass"
