import json
import logging
import tempfile
from pathlib import Path

import jsonschema
import pandas as pd
import pytest

from govio.metadata.relationship import (
    SCHEMA_PATH,
    RelationshipLoader,
    RelationshipValidationError,
    load_relationships,
)


@pytest.fixture
def sample_tables():
    return pd.DataFrame(
        {
            "full_table_name": ["db.schema.table1", "db.schema.table2"],
            "name": ["table1", "table2"],
            "schema": ["schema", "schema"],
        }
    )


@pytest.fixture
def sample_columns():
    return pd.DataFrame(
        {
            "column": [
                "db.schema.table1.col1",
                "db.schema.table1.col2",
                "db.schema.table2.col_a",
                "db.schema.table2.col_b",
            ]
        }
    )


@pytest.fixture
def ambiguous_tables():
    """两个数据源下同名 schema.table：后缀匹配多候选（必须不猜、报候选）。"""
    return pd.DataFrame(
        {
            "full_table_name": ["db1.schema.table1", "db2.schema.table1"],
            "name": ["table1", "table1"],
            "schema": ["schema", "schema"],
        }
    )


@pytest.fixture
def valid_json_data():
    return {
        "version": "1.0",
        "relationships": [
            {
                "description": "外键关联",
                "source": {"PhysicalTable": "db.schema.table1", "Cols": ["col1"]},
                "target": {"PhysicalTable": "db.schema.table2", "Cols": ["col_a"]},
                "relationship_type": "many_to_one",
            }
        ],
    }


def _write_rel_file(directory: Path, data: dict) -> str:
    path = directory / "relationships.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return str(path)


def _single_rel(source: str, target: str) -> dict:
    return {
        "version": "1.0",
        "relationships": [
            {
                "source": {"PhysicalTable": source, "Cols": ["col1"]},
                "target": {"PhysicalTable": target, "Cols": ["col_a"]},
                "relationship_type": "many_to_one",
            }
        ],
    }


def test_load_json_success(sample_tables, sample_columns, valid_json_data):
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(valid_json_data, f)
        f.flush()

        loader = RelationshipLoader(f.name, sample_tables, sample_columns)
        data = loader.load_json()

        assert data["version"] == "1.0"
        assert len(data["relationships"]) == 1


def test_validate_relationship_valid(sample_tables, sample_columns):
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump({"version": "1.0", "relationships": []}, f)
        f.flush()

        loader = RelationshipLoader(f.name, sample_tables, sample_columns)

        rel = {
            "source": {"PhysicalTable": "t1", "Cols": ["c1"]},
            "target": {"PhysicalTable": "t2", "Cols": ["c2"]},
            "relationship_type": "many_to_one",
        }

        assert loader.validate_relationship(rel, 0) is True


def test_validate_relationship_invalid_type(sample_tables, sample_columns):
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump({"version": "1.0", "relationships": []}, f)
        f.flush()

        loader = RelationshipLoader(f.name, sample_tables, sample_columns)

        rel = {
            "source": {"PhysicalTable": "t1", "Cols": ["c1"]},
            "target": {"PhysicalTable": "t2", "Cols": ["c2"]},
            "relationship_type": "invalid_type",
        }

        assert loader.validate_relationship(rel, 0) is False


def test_load_relationships_success(sample_tables, sample_columns, valid_json_data):
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(valid_json_data, f)
        f.flush()

        df = load_relationships(f.name, sample_tables, sample_columns)

        assert len(df) == 1
        assert df.iloc[0]["source"] == 0  # index of db.schema.table1 in sample_tables
        assert df.iloc[0]["target"] == 1  # index of db.schema.table2 in sample_tables
        assert df.iloc[0]["relationship_type"] == "many_to_one"
        assert df.iloc[0]["source_columns"] == "col1"
        assert df.iloc[0]["target_columns"] == "col_a"


def test_load_relationships_invalid_table(sample_tables, sample_columns, tmp_path):
    """未命中的裸表名：0 候选不猜，抛 RelationshipValidationError 并给全限定名指引。"""
    path = _write_rel_file(tmp_path, _single_rel("nonexistent", "db.schema.table2"))

    with pytest.raises(RelationshipValidationError) as exc:
        load_relationships(path, sample_tables, sample_columns)

    joined = "\n".join(exc.value.reasons)
    assert "nonexistent" in joined
    assert "表引用必须是 <datasource>.<schema>.<table>" in joined


def test_composite_key_relationship(sample_tables, sample_columns):
    data = {
        "version": "1.0",
        "relationships": [
            {
                "description": "复合键关联",
                "source": {
                    "PhysicalTable": "db.schema.table1",
                    "Cols": ["col1", "col2"],
                },
                "target": {
                    "PhysicalTable": "db.schema.table2",
                    "Cols": ["col_a", "col_b"],
                },
                "relationship_type": "many_to_many",
            }
        ],
    }

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(data, f)
        f.flush()

        df = load_relationships(f.name, sample_tables, sample_columns)

        assert len(df) == 1
        assert df.iloc[0]["source_columns"] == "col1,col2"
        assert df.iloc[0]["target_columns"] == "col_a,col_b"


def test_validate_table_and_columns_normalizes_both_endpoints_in_place(
    sample_tables, sample_columns, valid_json_data, tmp_path
):
    """端点合并 characterization：两列列表就地归一，端点 ID 使用原表行索引。"""
    path = _write_rel_file(tmp_path, {"version": "1.0", "relationships": []})
    loader = RelationshipLoader(path, sample_tables, sample_columns)
    rel = valid_json_data["relationships"][0]
    rel["source"]["Cols"] = ["COL1", "COL2"]
    rel["target"]["Cols"] = ["COL_A", "COL_B"]

    assert loader.validate_table_and_columns(rel, 0) is True
    assert rel["source"] == {
        "PhysicalTable": "db.schema.table1",
        "Cols": ["col1", "col2"],
        "ID": 0,
    }
    assert rel["target"] == {
        "PhysicalTable": "db.schema.table2",
        "Cols": ["col_a", "col_b"],
        "ID": 1,
    }


@pytest.mark.parametrize("invalid_role", ["source", "target"])
def test_validate_table_and_columns_failure_keeps_earlier_endpoint_changes(
    invalid_role, sample_tables, sample_columns, valid_json_data, tmp_path
):
    """失败 characterization：source 先于 target 处理，失败端不写 ID，先前修改不回滚。"""
    path = _write_rel_file(tmp_path, {"version": "1.0", "relationships": []})
    loader = RelationshipLoader(path, sample_tables, sample_columns)
    rel = valid_json_data["relationships"][0]
    original_target = {
        "PhysicalTable": "db.schema.table2",
        "Cols": ["COL_A"],
    }
    rel["source"]["Cols"] = ["COL1"]
    rel["target"]["Cols"] = ["COL_A"]
    rel[invalid_role]["Cols"] = ["missing"]

    assert loader.validate_table_and_columns(rel, 0) is False
    assert "ID" not in rel[invalid_role]
    if invalid_role == "source":
        assert rel["target"] == original_target
    else:
        assert rel["source"] == {
            "PhysicalTable": "db.schema.table1",
            "Cols": ["col1"],
            "ID": 0,
        }


# ---------------------------------------------------------------------------
# 表引用唯一后缀补全（owner 2026-12-26 裁决：两段式 / 裸表名唯一命中即补全）
# ---------------------------------------------------------------------------


def test_two_segment_reference_autocompleted(
    sample_tables, sample_columns, tmp_path, caplog
):
    """缺目录段的 schema.table：唯一后缀命中即补全，结果按全限定名解析。"""
    data = _single_rel("schema.table1", "schema.table2")
    path = _write_rel_file(tmp_path, data)

    loader = RelationshipLoader(path, sample_tables, sample_columns)
    with caplog.at_level(logging.INFO, logger="govio.metadata.relationship"):
        df = loader.load_relationships()

    assert len(df) == 1
    # 列校验与 ID 解析都走了补全后的全限定名（否则 db.schema.tableX.cols 对不上）
    assert df.iloc[0]["source"] == 0
    assert df.iloc[0]["target"] == 1
    assert loader._autocompletions == [
        ("schema.table1", "db.schema.table1"),
        ("schema.table2", "db.schema.table2"),
    ]
    # 补全只在内存：用户文件逐字节不变
    assert Path(path).read_text(encoding="utf-8") == json.dumps(
        data, ensure_ascii=False
    )


def test_autocompletion_logs_mapping_and_summary(
    sample_tables, sample_columns, tmp_path, caplog
):
    path = _write_rel_file(tmp_path, _single_rel("schema.table1", "schema.table2"))

    with caplog.at_level(logging.INFO, logger="govio.metadata.relationship"):
        load_relationships(path, sample_tables, sample_columns)

    assert "'schema.table1' 未使用全限定名，已补全为 'db.schema.table1'" in caplog.text
    # 成功时额外给一条汇总提示，指引用户改写文件，并附映射示例（CLI 默认不输出 info）
    assert "建议直接改写文件" in caplog.text
    assert "如 schema.table1 → db.schema.table1" in caplog.text


def test_bare_table_reference_autocompleted_with_warning(
    sample_tables, sample_columns, tmp_path, caplog
):
    """裸表名唯一命中同样补全，但升 warning（信息量最少）。"""
    path = _write_rel_file(tmp_path, _single_rel("table1", "db.schema.table2"))

    with caplog.at_level(logging.INFO, logger="govio.metadata.relationship"):
        df = load_relationships(path, sample_tables, sample_columns)

    assert len(df) == 1
    assert df.iloc[0]["source"] == 0
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert any("裸表名 'table1'" in r.getMessage() for r in warnings)


def test_ambiguous_suffix_reference_raises(ambiguous_tables, sample_columns, tmp_path):
    """同名 schema.table 跨数据源：多候选不补全，报错列候选。"""
    path = _write_rel_file(tmp_path, _single_rel("schema.table1", "db.schema.table2"))

    with pytest.raises(RelationshipValidationError) as exc:
        load_relationships(path, ambiguous_tables, sample_columns)

    joined = "\n".join(exc.value.reasons)
    assert "2 个候选" in joined
    assert "db1.schema.table1" in joined
    assert "db2.schema.table1" in joined
    assert "请写全限定名" in joined


def test_candidate_list_capped_at_ten(tmp_path, sample_columns):
    """候选多于 10 个时列表截断以「…」收尾（避免刷屏）。"""
    tables = pd.DataFrame(
        {
            "full_table_name": [f"ds{i}.schema.table1" for i in range(12)],
            "name": ["table1"] * 12,
            "schema": ["schema"] * 12,
        }
    )
    path = _write_rel_file(tmp_path, _single_rel("schema.table1", "ds0.schema.table1"))

    with pytest.raises(RelationshipValidationError) as exc:
        load_relationships(path, tables, sample_columns)

    joined = "\n".join(exc.value.reasons)
    assert "12 个候选" in joined
    assert "…" in joined
    listed = [c for c in (f"ds{i}.schema.table1" for i in range(12)) if c in joined]
    assert len(listed) == 10  # 只列前 10 个


def test_four_segment_reference_reports_qualified_name_hint(
    sample_tables, sample_columns, tmp_path
):
    """4 段及以上的错位输入：0 候选 → 可读报错（不退化成裸 schema 报错）。"""
    path = _write_rel_file(
        tmp_path, _single_rel("db.schema.table1.extra", "db.schema.table2")
    )

    with pytest.raises(RelationshipValidationError) as exc:
        load_relationships(path, sample_tables, sample_columns)

    joined = "\n".join(exc.value.reasons)
    assert "db.schema.table1.extra" in joined
    assert "表引用必须是 <datasource>.<schema>.<table>" in joined


# ---------------------------------------------------------------------------
# schema 侧严格：包内 relationship_schema.json 要求全限定名（pattern）
#
# CLI/loader 侧对可补全的两段式宽容（上面用例），schema 侧仍按全限定名拒绝——
# 两侧分工见 docs/specs/metadata.md「Relationship 表引用：schema 严格 + CLI 宽容」。
# ---------------------------------------------------------------------------


def test_two_segment_table_ref_rejected_by_schema():
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    data = _single_rel("chocolate.fact_sales", "chocolate.dim_product")

    with pytest.raises(jsonschema.ValidationError, match="does not match"):
        jsonschema.validate(instance=data, schema=schema)


def test_fully_qualified_table_ref_passes_schema():
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    data = _single_rel(
        "chocolate.chocolate.fact_sales", "chocolate.chocolate.dim_product"
    )

    jsonschema.validate(instance=data, schema=schema)


# ---------------------------------------------------------------------------
# 数据源作用域解析（round11 Q4：meta rel --datasource，确定性而非全局猜测）
# ---------------------------------------------------------------------------


@pytest.fixture
def two_source_tables():
    """两个数据源下同名 schema.table（作用域解析的判别场景）。"""
    return pd.DataFrame(
        {
            "full_table_name": [
                "chocolate.chocolate.fact_sales",
                "chocolate.chocolate.dim_product",
                "other.chocolate.fact_sales",
                "other.chocolate.dim_product",
            ],
            "name": ["fact_sales", "dim_product", "fact_sales", "dim_product"],
            "schema": ["chocolate", "chocolate", "chocolate", "chocolate"],
        }
    )


@pytest.fixture
def two_source_columns():
    return pd.DataFrame(
        {
            "column": [
                "chocolate.chocolate.fact_sales.product_id",
                "chocolate.chocolate.dim_product.product_id",
                "other.chocolate.fact_sales.product_id",
                "other.chocolate.dim_product.product_id",
            ]
        }
    )


def _product_rel(source: str, target: str) -> dict:
    """source.product_id → target.product_id 的多对一关系文件内容。"""
    return {
        "version": "1.0",
        "relationships": [
            {
                "source": {"PhysicalTable": source, "Cols": ["product_id"]},
                "target": {"PhysicalTable": target, "Cols": ["product_id"]},
                "relationship_type": "many_to_one",
            }
        ],
    }


def _load_scoped(
    tmp_path, tables, columns, source_ref, target_ref, datasource, **kwargs
):
    path = _write_rel_file(tmp_path, _product_rel(source_ref, target_ref))
    loader = RelationshipLoader(path, tables, columns, datasource=datasource, **kwargs)
    return loader, loader.load_relationships()


def test_scoped_two_segment_ref_resolves_to_datasource(
    two_source_tables, two_source_columns, tmp_path, caplog
):
    """两段式 chocolate.* + --datasource chocolate → 确定性解析（无作用域则多候选）。"""
    path = _write_rel_file(
        tmp_path, _product_rel("chocolate.fact_sales", "chocolate.dim_product")
    )
    loader = RelationshipLoader(
        path, two_source_tables, two_source_columns, datasource="chocolate"
    )

    with caplog.at_level(logging.INFO, logger="govio.metadata.relationship"):
        df = loader.load_relationships()

    assert df.iloc[0]["source"] == 0  # chocolate.chocolate.fact_sales
    assert df.iloc[0]["target"] == 1
    assert loader._autocompletions == [
        ("chocolate.fact_sales", "chocolate.chocolate.fact_sales"),
        ("chocolate.dim_product", "chocolate.chocolate.dim_product"),
    ]
    assert (
        "已按 --datasource chocolate 解析为 'chocolate.chocolate.fact_sales'"
        in caplog.text
    )


def test_scoped_bare_table_resolves_within_datasource(
    two_source_tables, two_source_columns, tmp_path
):
    """裸表名 + --datasource other → 只在该数据源内解析（全局会撞 2 候选）。"""
    _, df = _load_scoped(
        tmp_path,
        two_source_tables,
        two_source_columns,
        "fact_sales",
        "dim_product",
        datasource="other",
    )

    assert df.iloc[0]["source"] == 2  # other.chocolate.fact_sales
    assert df.iloc[0]["target"] == 3


def test_scoped_resolution_keeps_file_bytes(
    two_source_tables, two_source_columns, tmp_path
):
    """作用域解析同样只在内存：用户 JSON 逐字节不变。"""
    data = _product_rel("chocolate.fact_sales", "chocolate.dim_product")
    path = _write_rel_file(tmp_path, data)

    load_relationships(
        path,
        two_source_tables,
        two_source_columns,
        datasource="chocolate",
    )

    assert Path(path).read_text(encoding="utf-8") == json.dumps(
        data, ensure_ascii=False
    )


def test_scoped_conflicting_datasource_raises(
    two_source_tables, two_source_columns, tmp_path
):
    """全限定引用属于另一数据源 → 报跨源矛盾（不静默改用 chocolate 的表）。"""
    path = _write_rel_file(
        tmp_path,
        _product_rel(
            "chocolate.chocolate.fact_sales", "chocolate.chocolate.dim_product"
        ),
    )
    loader = RelationshipLoader(
        path, two_source_tables, two_source_columns, datasource="other"
    )

    with pytest.raises(RelationshipValidationError) as exc:
        loader.load_relationships()

    joined = "\n".join(exc.value.reasons)
    assert "表 'chocolate.chocolate.fact_sales' 属于数据源 'chocolate'" in joined
    assert "与 --datasource 'other' 不一致" in joined
    assert "或把 --datasource 改为 'chocolate'" in joined


def test_scoped_missing_table_within_datasource(
    two_source_tables, two_source_columns, tmp_path
):
    """作用域内 0 候选 → 原因说明「在数据源 X 内不存在」，与全局口径区分。"""
    path = _write_rel_file(
        tmp_path, _product_rel("chocolate.nope", "chocolate.dim_product")
    )

    with pytest.raises(RelationshipValidationError) as exc:
        load_relationships(
            path, two_source_tables, two_source_columns, datasource="chocolate"
        )

    joined = "\n".join(exc.value.reasons)
    assert "表 'chocolate.nope' 在数据源 'chocolate' 内不存在（无候选）" in joined
    assert "表引用必须是 <datasource>.<schema>.<table>" in joined
    assert "在 PhysicalTable 中没有任何后缀匹配" not in joined


def test_scoped_ambiguous_within_datasource(tmp_path):
    """同一数据源内两个 schema 同名表 → 仍不猜，列该数据源内候选。"""
    tables = pd.DataFrame(
        {
            "full_table_name": [
                "chocolate.s1.fact_sales",
                "chocolate.s2.fact_sales",
                "other.chocolate.fact_sales",
            ],
            "name": ["fact_sales"] * 3,
        }
    )
    columns = pd.DataFrame({"column": ["chocolate.s1.fact_sales.product_id"]})
    path = _write_rel_file(
        tmp_path, _product_rel("fact_sales", "chocolate.s1.fact_sales")
    )

    with pytest.raises(RelationshipValidationError) as exc:
        load_relationships(path, tables, columns, datasource="chocolate")

    joined = "\n".join(exc.value.reasons)
    assert "表 'fact_sales' 在数据源 'chocolate' 内有 2 个候选" in joined
    assert "chocolate.s1.fact_sales" in joined and "chocolate.s2.fact_sales" in joined
    assert "other.chocolate.fact_sales" not in joined  # 作用域外候选不出现在列表里


def test_without_datasource_keeps_global_ambiguity(
    two_source_tables, two_source_columns, tmp_path
):
    """无 --datasource：仍是 Q1 的全局多候选报错（作用域逻辑不得泄漏到默认路径）。"""
    path = _write_rel_file(
        tmp_path, _product_rel("chocolate.fact_sales", "chocolate.dim_product")
    )

    with pytest.raises(RelationshipValidationError) as exc:
        load_relationships(path, two_source_tables, two_source_columns)

    joined = "\n".join(exc.value.reasons)
    assert "有 2 个候选" in joined
    assert "在数据源" not in joined
