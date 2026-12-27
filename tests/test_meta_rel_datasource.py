"""`meta rel --datasource`：数据源作用域下的确定性表引用解析（CLI 层）。

不带 `--datasource` 时保持 Q1 口径（全局唯一后缀补全 + 0/多候选报错）；带
`--datasource X` 时：`<X>.<引用>` 精确命中 → 该数据源内后缀唯一；跨源矛盾、
作用域内 0/多候选、数据源不存在一律报错退 1，且都不动既有 RELATES_TO.csv。
"""

import argparse
import json

import pytest

from govio.cli.meta import cmd_rel, step_rel_export

RELATES_TO_HEADER = [
    ":START_ID(PhysicalTable)",
    ":END_ID(PhysicalTable)",
    "relationship_type",
    "description",
    "source_columns",
    "target_columns",
]

# 两个数据源下同名 schema.table（chocolate.chocolate.* 与 other.chocolate.*）：
# 带 --datasource 时可确定性解析，不带时必然多候选
DATASOURCE_CSV = (
    ":ID(Datasource),datasource_name,comment,source_type,filter\n"
    "DS1,chocolate,,duckdb,\n"
    "DS2,other,,postgres,\n"
)

PHYSICAL_TABLE_CSV = (
    ":ID(PhysicalTable),full_table_name,name\n"
    "PT1,chocolate.chocolate.fact_sales,fact_sales\n"
    "PT2,chocolate.chocolate.dim_product,dim_product\n"
    "PT3,other.chocolate.fact_sales,fact_sales\n"
    "PT4,other.chocolate.dim_product,dim_product\n"
)

COL_CSV = (
    ":ID(Col),column,name\n"
    "CO1,chocolate.chocolate.fact_sales.product_id,product_id\n"
    "CO2,chocolate.chocolate.dim_product.product_id,product_id\n"
    "CO3,other.chocolate.fact_sales.product_id,product_id\n"
    "CO4,other.chocolate.dim_product.product_id,product_id\n"
)


@pytest.fixture
def csv_dir(tmp_path):
    """只含节点 CSV（含 Datasource 帧）的既有输出目录，等价于 meta meta 产物。"""
    out = tmp_path / "out"
    out.mkdir()
    (out / "Datasource.csv").write_text(DATASOURCE_CSV, encoding="utf-8")
    (out / "PhysicalTable.csv").write_text(PHYSICAL_TABLE_CSV, encoding="utf-8")
    (out / "Col.csv").write_text(COL_CSV, encoding="utf-8")
    return out


def _write_two_segment_rel(tmp_path) -> str:
    """两段式引用（缺数据源段）：`chocolate.fact_sales` → `chocolate.dim_product`。"""
    data = {
        "version": "1.0",
        "relationships": [
            {
                "source": {
                    "PhysicalTable": "chocolate.fact_sales",
                    "Cols": ["product_id"],
                },
                "target": {
                    "PhysicalTable": "chocolate.dim_product",
                    "Cols": ["product_id"],
                },
                "relationship_type": "many_to_one",
                "description": "事实表产品外键",
            }
        ],
    }
    path = tmp_path / "rel_two_segment.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return str(path)


def _write_three_segment_rel(tmp_path) -> str:
    """全限定引用 chocolate.chocolate.*（与 --datasource other 矛盾时用）。"""
    data = {
        "version": "1.0",
        "relationships": [
            {
                "source": {
                    "PhysicalTable": "chocolate.chocolate.fact_sales",
                    "Cols": ["product_id"],
                },
                "target": {
                    "PhysicalTable": "chocolate.chocolate.dim_product",
                    "Cols": ["product_id"],
                },
                "relationship_type": "many_to_one",
            }
        ],
    }
    path = tmp_path / "rel_three_segment.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return str(path)


def _relates_to_rows(out):
    lines = (out / "RELATES_TO.csv").read_text(encoding="utf-8").splitlines()
    assert lines[0] == ",".join(RELATES_TO_HEADER)
    return [line.split(",")[:2] for line in lines[1:]]


def _cmd_rel(out, rel_file, datasource=None):
    return cmd_rel(
        argparse.Namespace(file=rel_file, output=str(out), datasource=datasource)
    )


def test_two_segment_ref_without_datasource_is_ambiguous(csv_dir, tmp_path, capsys):
    """不带 --datasource：Q1 口径的全局后缀多候选 → 报错退 1，不写 CSV。"""
    with pytest.raises(SystemExit) as exc:
        _cmd_rel(csv_dir, _write_two_segment_rel(tmp_path))

    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "❌ 关系文件校验失败" in err
    assert "2 个候选" in err
    assert "chocolate.chocolate.fact_sales" in err
    assert "other.chocolate.fact_sales" in err
    assert "在数据源" not in err  # 无作用域时不出现作用域措辞
    assert not (csv_dir / "RELATES_TO.csv").exists()


def test_two_segment_ref_scoped_to_chocolate(csv_dir, tmp_path, capsys):
    """--datasource chocolate：两段式确定性解析到 chocolate.*，成功文案与 Q1 一致。"""
    rel_file = _write_two_segment_rel(tmp_path)

    assert step_rel_export(csv_dir, rel_file, datasource="chocolate")

    out_text = capsys.readouterr().out
    assert f"✓ RELATES_TO 已导出: 1 个关系 来自[{rel_file}]" in out_text
    assert _relates_to_rows(csv_dir) == [["PT1", "PT2"]]


def test_two_segment_ref_scoped_to_other(csv_dir, tmp_path):
    """同一份两段式文件 --datasource other → 解析到 other.* 的两张表。"""
    assert step_rel_export(
        csv_dir, _write_two_segment_rel(tmp_path), datasource="other"
    )

    assert _relates_to_rows(csv_dir) == [["PT3", "PT4"]]


def test_scoped_cross_datasource_conflict_rejected(csv_dir, tmp_path, capsys):
    """全限定引用与 --datasource 矛盾 → 报「属于数据源 A」并退 1，CSV 逐字节不变。"""
    (csv_dir / "RELATES_TO.csv").write_text(
        ",".join(RELATES_TO_HEADER) + "\nPT1,PT2,one_to_one,既有边,x,x\n",
        encoding="utf-8",
    )
    before = (csv_dir / "RELATES_TO.csv").read_bytes()
    capsys.readouterr()

    with pytest.raises(SystemExit) as exc:
        _cmd_rel(csv_dir, _write_three_segment_rel(tmp_path), datasource="other")

    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "属于数据源 'chocolate'，与 --datasource 'other' 不一致" in err
    assert "✓" not in err
    assert (csv_dir / "RELATES_TO.csv").read_bytes() == before


def test_unknown_datasource_exits_1_with_available_list(csv_dir, tmp_path, capsys):
    """--datasource nope（不在 Datasource.csv）→ 报可用列表并退 1，不写 CSV。"""
    with pytest.raises(SystemExit) as exc:
        _cmd_rel(csv_dir, _write_two_segment_rel(tmp_path), datasource="nope")

    assert exc.value.code == 1
    assert (
        "❌ 数据源 'nope' 不存在（可用: chocolate、other）" in capsys.readouterr().err
    )
    assert not (csv_dir / "RELATES_TO.csv").exists()


def test_missing_datasource_frame_fails_closed(csv_dir, tmp_path, capsys):
    """目录无 Datasource.csv 时无法校验作用域：报错退 1（不静默降级成全局解析）。"""
    (csv_dir / "Datasource.csv").unlink()

    with pytest.raises(SystemExit) as exc:
        _cmd_rel(csv_dir, _write_two_segment_rel(tmp_path), datasource="chocolate")

    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "❌ 无法校验 --datasource 'chocolate'：本目录没有 Datasource.csv" in err
    assert not (csv_dir / "RELATES_TO.csv").exists()


def test_cmd_rel_without_datasource_attribute_still_works(csv_dir, tmp_path):
    """旧调用方（Namespace 无 datasource 属性）按 Q1 行为运行，不因新参数破坏。"""
    with pytest.raises(SystemExit) as exc:
        cmd_rel(
            argparse.Namespace(
                file=_write_two_segment_rel(tmp_path), output=str(csv_dir)
            )
        )

    assert exc.value.code == 1  # 多候选（Q1 口径），不是 AttributeError
