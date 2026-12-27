"""入仓样例数据与两份 JSON Schema 的一致性锁定（round11 Q1）。

入仓 5 份样例（`data/` 下）必须整份 PASS 收紧后的 metric / relationship schema，
且走真实加载路径（`MetricLoader` / `load_relationships`），不只是 jsonschema 裸校验：
加载器还会做引用完整性（source_tables 表存在、derived_from 在文件内、Cols 在 Col 中）。

夹具按样例文件自身的引用合成 PhysicalTable / Col（样例文件是示例数据，没有配套
CSV）：表名、列名全部取自文件里的全限定引用，因此一旦有人把样例改回两段式或写了
不存在的列，用例立即失败。

`data/` 在 `.gitignore` 里（本地样例目录），CI 无此目录时用例自动 skip；改动样例后
请在本地跑 `uv run pytest tests/test_sample_data_schema.py -q` 取 PASS 证据。
"""

import json
from pathlib import Path

import pandas as pd
import pytest

from govio.metadata.metric import MetricLoader
from govio.metadata.relationship import load_relationships

DATA_DIR = Path(__file__).parent.parent / "data"

METRIC_SAMPLES = [
    "metrics_sales_compass.json",
    "chocolate_metrics.json",
    "chocolate_metrics.normalized.json",
]

RELATIONSHIP_SAMPLES = [
    "chocolate_relationships.json",
    "chocolate_relationships.normalized.json",
]


def _sample(name: str) -> Path:
    """样例文件路径；`data/` 是本地样例目录（.gitignore `/data/`），CI 无此目录时跳过。"""
    path = DATA_DIR / name
    if not path.is_file():
        pytest.skip(f"本地样例目录 data/ 中无 {name}（该目录不入仓，CI 跳过）")
    return path


def _read(name: str) -> dict:
    return json.loads(_sample(name).read_text(encoding="utf-8"))


def _frames(tables: list[str], columns: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    df_tables = pd.DataFrame(
        {
            "full_table_name": tables,
            "name": [t.rsplit(".", 1)[-1] for t in tables],
        }
    )
    df_columns = pd.DataFrame(
        {
            "column": columns,
            "column_name": [c.rsplit(".", 1)[-1] for c in columns],
            "full_table_name": [c.rsplit(".", 1)[0] for c in columns],
        }
    )
    return df_tables, df_columns


def _metric_frames(data: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    tables: list[str] = []
    columns: list[str] = []
    for metric in data["metrics"]:
        for source_table in metric.get("source_tables") or []:
            full_table_name = source_table["full_table_name"]
            if full_table_name not in tables:
                tables.append(full_table_name)
            for column in source_table.get("columns") or []:
                full_col_name = f"{full_table_name}.{column['column_name']}"
                if full_col_name not in columns:
                    columns.append(full_col_name)
    return _frames(tables, columns)


def _relationship_frames(data: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    tables: list[str] = []
    columns: list[str] = []
    for relationship in data["relationships"]:
        for role in ("source", "target"):
            ref = relationship[role]
            if ref["PhysicalTable"] not in tables:
                tables.append(ref["PhysicalTable"])
            for column in ref["Cols"]:
                full_col_name = f"{ref['PhysicalTable']}.{column}"
                if full_col_name not in columns:
                    columns.append(full_col_name)
    return _frames(tables, columns)


@pytest.mark.parametrize("filename", METRIC_SAMPLES)
def test_metric_sample_passes_schema(filename: str):
    data = _read(filename)
    df_tables, df_columns = _metric_frames(data)

    loader = MetricLoader(str(_sample(filename)), df_tables, df_columns)

    assert len(loader.Metric) == len(data["metrics"])


@pytest.mark.parametrize("filename", RELATIONSHIP_SAMPLES)
def test_relationship_sample_passes_schema(filename: str):
    data = _read(filename)
    df_tables, df_columns = _relationship_frames(data)

    df = load_relationships(str(_sample(filename)), df_tables, df_columns)

    assert len(df) == len(data["relationships"])


def test_metric_sample_table_refs_are_fully_qualified():
    """样例里的表引用必须三段式（除 schema pattern 外再锁一次可读性口径）。"""
    for filename in METRIC_SAMPLES:
        for metric in _read(filename)["metrics"]:
            for source_table in metric.get("source_tables") or []:
                parts = source_table["full_table_name"].split(".")
                assert len(parts) == 3, f"{filename}: {source_table['full_table_name']}"
