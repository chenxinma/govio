"""CSV 产物 golden 锁定 —— 迁移前后逐字节一致（round8 A3）。

覆盖：
1. `meta` step 管线（mock loader）：全 6 节点 + 8 类边（SUPERSEDES 由序列化层
   专项用例覆盖，metric 层当前恒为空边）
2. `export.make_csv` 老路径
3. 仓储 export 序列化层（SUPERSEDES 带 `change_description` 属性列）

golden 基线在迁移前捕获并入仓（tests/golden/graphmodel/）。重捕获：
`GOVIO_GOLDEN_REGEN=1 uv run --no-sync pytest tests/test_graphmodel_golden.py`。
步骤管线 / SUPERSEDES 用例的写盘主体已随 A4 仓储化迁移到 `MetadataRepository.export_csv`，
golden 字节不变（export 逐字节复刻 merge 产物）。

行终止符口径：`to_csv` 用 `os.linesep`（Windows CRLF / Linux LF），golden 文件统一
存 LF，比对时双方归一到 LF 后逐字节比较（跨平台唯一差异只可能来自行终止符；
本次迁移在同一平台上前后对比为纯逐字节一致）。
"""

import json
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd

GOLDEN_DIR = Path(__file__).parent / "golden" / "graphmodel"
REGEN = os.environ.get("GOVIO_GOLDEN_REGEN") == "1"


def _normalize(data: bytes) -> bytes:
    return data.replace(b"\r\n", b"\n")


# ---------------------------------------------------------------------------
# mock loader 数据（形状对齐 tests/test_meta_export_ids.py）
# ---------------------------------------------------------------------------


def _mock_tds_tables():
    return pd.DataFrame(
        {
            "full_table_name": ["billing.dm.orders", "billing.dm.customers"],
            "schema": ["dm", "dm"],
            "table_name": ["orders", "customers"],
            "name": ["Orders", "Customers"],
            "data_entity_type": ["MYSQL_TABLE", "MYSQL_TABLE"],
            "database_name": ["db", "db"],
        }
    )


def _mock_tds_columns():
    return pd.DataFrame(
        {
            "column": [
                "billing.dm.orders.id",
                "billing.dm.orders.amount",
                "billing.dm.customers.id",
            ],
            "column_name": ["id", "amount", "id"],
            "name": ["ID", "Amount", "ID"],
            "full_table_name": [
                "billing.dm.orders",
                "billing.dm.orders",
                "billing.dm.customers",
            ],
            "data_entity_type": ["MYSQL_COLUMN"] * 3,
            "dtype": ["int", "decimal", "int"],
            "size": [0, 10, 0],
            "precision": [0, 10, 0],
            "scale": [0, 2, 0],
            "order_no": [1, 2, 1],
            "data_type": ["int", "decimal(10,2)", "int"],
        }
    )


def _mock_stds():
    return pd.DataFrame(
        {
            "standard_id": ["std_amount"],
            "name": ["Amount Standard"],
            "data_type": ["decimal"],
        }
    )


def _mock_compliance():
    return pd.DataFrame(
        {"column": ["billing.dm.orders.amount"], "standard_id": ["std_amount"]}
    )


def _write_datasources_file(tmp_path):
    data = {
        "version": "1.0",
        "datasources": [
            {
                "datasource_name": "billing",
                "comment": "billing（测试）",
                "source_type": "mysql",
                "filter": {"schemas": ["dm"]},
            }
        ],
    }
    path = tmp_path / "datasource.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return str(path)


def _write_relationship_file(tmp_path):
    data = {
        "version": "1.0",
        "relationships": [
            {
                "description": "下单客户",
                "source": {"PhysicalTable": "billing.dm.orders", "Cols": ["id"]},
                "target": {"PhysicalTable": "billing.dm.customers", "Cols": ["id"]},
                "relationship_type": "many_to_one",
            }
        ],
    }
    path = tmp_path / "relationship.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return str(path)


def _write_metric_file(tmp_path):
    data = {
        "version": "1.0",
        "metrics": [
            {
                "code": "m_total_amount",
                "name": "Total Amount",
                "business_definition": "总金额",
                "type": "atomic",
                "unit": "元",
                "data_type": "decimal",
                "source_layer": "DM",
                "source_tables": [
                    {
                        "full_table_name": "billing.dm.orders",
                        "columns": [{"column_name": "amount", "role": "measure"}],
                    }
                ],
                "dimensions": [{"code": "dim_time", "usage_type": "group"}],
            },
            {
                "code": "m_avg_amount",
                "name": "Avg Amount",
                "business_definition": "平均金额",
                "type": "derived",
                "formula": "m_total_amount / 2",
                "derived_from": ["m_total_amount"],
                "unit": "元",
                "data_type": "decimal",
                "source_layer": "DM",
            },
        ],
        "shared_dimensions": [
            {"code": "dim_time", "name": "Time", "granularity": "day"}
        ],
    }
    path = tmp_path / "metric.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return str(path)


# ---------------------------------------------------------------------------
# golden 比对
# ---------------------------------------------------------------------------


def _assert_matches_golden(out_dir: Path, golden_sub: str) -> None:
    golden_dir = GOLDEN_DIR / golden_sub
    produced = sorted(p.name for p in out_dir.glob("*.csv"))
    if REGEN:
        golden_dir.mkdir(parents=True, exist_ok=True)
        for name in produced:
            (golden_dir / name).write_bytes(_normalize((out_dir / name).read_bytes()))
    expected = sorted(p.name for p in golden_dir.glob("*.csv"))
    assert produced == expected, (
        f"{golden_sub}: 产物文件集与 golden 不一致: 产物={produced} golden={expected}"
    )
    for name in produced:
        actual = _normalize((out_dir / name).read_bytes())
        wanted = _normalize((golden_dir / name).read_bytes())
        assert actual == wanted, (
            f"{golden_sub}/{name} 与 golden 不一致（CSV 产物字节漂移）"
        )


# ---------------------------------------------------------------------------
# 用例
# ---------------------------------------------------------------------------


def test_step_pipeline_csv_bytes_match_golden(tmp_path):
    """meta step 管线（TDS + std + compliance + rel + metric）CSV 逐字节锁定。"""
    from govio.cli.meta import (
        step_compliance_export,
        step_meta_export,
        step_metric_export,
        step_rel_export,
        step_std_export,
    )

    ds_file = _write_datasources_file(tmp_path)
    rel_file = _write_relationship_file(tmp_path)
    metric_file = _write_metric_file(tmp_path)
    out = tmp_path / "out"

    with (
        patch("govio.cli.meta.steps.TDSLoader") as tds_m,
        patch("govio.cli.meta.common.DuckDBLoader"),
        patch("govio.cli.meta.steps.StandardLoader") as std_m,
    ):
        tds_m.return_value.PhysicalTable = _mock_tds_tables()
        tds_m.return_value.Col = _mock_tds_columns()
        std_m.return_value.Standard = _mock_stds()
        std_m.return_value.StdCompliance = _mock_compliance()

        assert step_meta_export(
            out,
            source="tds",
            kundb="mysql://x",
            workspace_uuid="ws",
            datasource_file=ds_file,
        )
        step_std_export(out, "mysql://x", "ws")
        step_compliance_export(out, "mysql://x", "ws", ds_file)
        step_rel_export(out, rel_file)
        assert step_metric_export(out, metric_file)

    _assert_matches_golden(out, "steps")


def test_make_csv_bytes_match_golden(tmp_path):
    """export.make_csv 老路径 CSV 逐字节锁定。"""
    from govio.metadata import export as metadata_export

    ds_file = _write_datasources_file(tmp_path)
    rel_file = _write_relationship_file(tmp_path)
    metric_file = _write_metric_file(tmp_path)
    out = tmp_path / "out"
    out.mkdir()

    with (
        patch.object(
            metadata_export,
            "TDSLoader",
            lambda *a, **k: MagicMock(
                PhysicalTable=_mock_tds_tables(), Col=_mock_tds_columns()
            ),
        ),
        patch.object(
            metadata_export,
            "StandardLoader",
            lambda *a, **k: MagicMock(
                Standard=_mock_stds(), StdCompliance=_mock_compliance()
            ),
        ),
    ):
        metadata_export.make_csv(
            output=out,
            db="mysql://x",
            workspace_uuid="ws",
            datasource_file=ds_file,
            relationship_file=rel_file,
            metric_file=metric_file,
        )

    _assert_matches_golden(out, "make_csv")


def test_supersedes_edge_serialization_matches_golden(tmp_path):
    """仓储 export 序列化层：SUPERSEDES（含 change_description 属性列）。

    A5 内核校验前置：Wave 1（PT/Col）+ 端点 Metric 节点随批提供；本 golden
    只锁 SUPERSEDES.csv 字节（前置节点仅为通过校验，不进锁定范围，golden
    文件集不动）。
    """
    from govio.metadata.repository import MetadataRepository

    start, end = ":START_ID(Metric)", ":END_ID(Metric)"
    df = pd.DataFrame(
        {
            start: ["MEAAAAAAAA", "MEBBBBBBBB"],
            end: ["MECCCCCCCC", "MEAAAAAAAA"],
            "change_description": ["口径调整", "单位换算"],
        }
    )
    out = tmp_path / "out"
    out.mkdir()
    repo = MetadataRepository(tmp_path / "meta.sqlite3")
    repo.apply(
        repo.diff(
            {
                "PhysicalTable": pd.DataFrame(
                    [
                        {
                            "node_id": "PT1",
                            "full_table_name": "billing.dm.orders",
                            "name": "O",
                        }
                    ]
                ),
                "Col": pd.DataFrame(
                    [{"node_id": "CO1", "column": "billing.dm.orders.id", "name": "ID"}]
                ),
                "Metric": pd.DataFrame(
                    [
                        {"node_id": "MEAAAAAAAA", "code": "m_a", "name": "A"},
                        {"node_id": "MEBBBBBBBB", "code": "m_b", "name": "B"},
                        {"node_id": "MECCCCCCCC", "code": "m_c", "name": "C"},
                    ]
                ),
                "SUPERSEDES": df,
            }
        )
    )
    repo.export_csv(out)

    actual = _normalize((out / "SUPERSEDES.csv").read_bytes())
    wanted = _normalize((GOLDEN_DIR / "supersedes" / "SUPERSEDES.csv").read_bytes())
    assert actual == wanted, "supersedes/SUPERSEDES.csv 与 golden 不一致（字节漂移）"
