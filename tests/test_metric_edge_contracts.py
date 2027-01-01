"""五类指标边在 CLI 步骤与老路径 CSV 导出中的行为契约。"""

from types import SimpleNamespace

import pandas as pd
import pytest

from govio.cli.meta import steps
from govio.metadata.node_id import make_id

EDGE_ATTRIBUTES = {
    "USES_TABLE": "uses_table_edges",
    "REFERS_COLUMN": "refers_column_edges",
    "DERIVED_FROM": "derived_from_edges",
    "DIMENSION_USED": "dimension_used_edges",
    "SUPERSEDES": "supersedes_edges",
}
BULK_FILES = (
    ("-n", "PhysicalTable.csv"),
    ("-n", "Col.csv"),
    ("-n", "Datasource.csv"),
    ("-n", "Standard.csv"),
    ("-r", "HAS_COLUMN.csv"),
    ("-r", "OWNS.csv"),
    ("-n", "Metric.csv"),
    ("-n", "Dimension.csv"),
    ("-r", "USES_TABLE.csv"),
    ("-r", "REFERS_COLUMN.csv"),
    ("-r", "DERIVED_FROM.csv"),
    ("-r", "DIMENSION_USED.csv"),
    ("-r", "SUPERSEDES.csv"),
)


def _node_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    tables = pd.DataFrame(
        {
            "full_table_name": ["billing.dm.orders", "billing.dm.customers"],
            "schema": ["dm", "dm"],
            "table_name": ["orders", "customers"],
            "name": ["Orders", "Customers"],
        }
    )
    columns = pd.DataFrame(
        {
            "column": ["billing.dm.orders.id", "billing.dm.orders.amount"],
            "column_name": ["id", "amount"],
            "name": ["ID", "Amount"],
            "full_table_name": ["billing.dm.orders", "billing.dm.orders"],
        }
    )
    tables["node_id"] = [make_id("PhysicalTable", v) for v in tables["full_table_name"]]
    columns["node_id"] = [make_id("Col", v) for v in columns["column"]]
    return tables, columns


def _metric_edges():
    return SimpleNamespace(
        Metric=pd.DataFrame({"code": ["m1", "m2"], "name": ["M1", "M2"]}),
        Dimension=pd.DataFrame({"code": ["d1", "d2"], "name": ["D1", "D2"]}),
        uses_table_edges=pd.DataFrame(
            {":START_ID(Metric)": [0], ":END_ID(PhysicalTable)": [1]}
        ),
        refers_column_edges=pd.DataFrame(
            {
                ":START_ID(Metric)": [0, 1],
                ":END_ID(Col)": [1, 0],
                "role": ["measure", "filter"],
            }
        ),
        derived_from_edges=pd.DataFrame(
            {":START_ID(Metric)": [1], ":END_ID(Metric)": [0]}
        ),
        dimension_used_edges=pd.DataFrame(
            {
                ":START_ID(Metric)": [0],
                ":END_ID(Dimension)": [1],
                "usage_type": ["group"],
            }
        ),
        supersedes_edges=pd.DataFrame(
            {
                ":START_ID(Metric)": [1],
                ":END_ID(Metric)": [0],
                "change_description": ["旧定义"],
            }
        ),
    )


def _write_datasources_file(tmp_path):
    path = tmp_path / "datasource.json"
    path.write_text(
        '{"version":"1.0","datasources":[{"datasource_name":"billing",'
        '"source_type":"mysql","filter":{"schemas":["dm"]}}]}',
        encoding="utf-8",
    )
    return str(path)


class _CaptureRepo:
    def __init__(self, tables, columns):
        self.frames = {"PhysicalTable": tables.copy(), "Col": columns.copy()}
        self.captured = None
        self.applied = None
        self.exported = False

    def adopt_csv_dir(self, output):
        pass

    def node_frame(self, node_type):
        return self.frames.get(node_type)

    def diff(self, frames):
        self.captured = frames
        return frames

    def apply(self, changes):
        self.applied = changes
        self.frames.update(changes)

    def export_csv(self, output):
        self.exported = True


def _install_legacy(monkeypatch, tables, columns, loader=None):
    from govio.metadata import export as metadata_export

    monkeypatch.setattr(
        metadata_export,
        "TDSLoader",
        lambda *args, **kwargs: SimpleNamespace(
            PhysicalTable=tables.copy(), Col=columns.copy()
        ),
    )
    monkeypatch.setattr(
        metadata_export,
        "StandardLoader",
        lambda *args, **kwargs: SimpleNamespace(
            Standard=pd.DataFrame({"standard_id": ["STD1"], "name": ["标准一"]})
        ),
    )
    if loader is not None:
        monkeypatch.setattr(
            metadata_export, "MetricLoader", lambda *args, **kwargs: loader
        )
    return metadata_export


def _ids(tables, columns, loader):
    return {
        "PhysicalTable": [
            make_id("PhysicalTable", v) for v in tables["full_table_name"]
        ],
        "Col": [make_id("Col", v) for v in columns["column"]],
        "Metric": [make_id("Metric", v) for v in loader.Metric["code"]],
        "Dimension": [make_id("Dimension", v) for v in loader.Dimension["code"]],
    }


def _expected_edges(loader, ids):
    expected = {}
    specs = (
        ("USES_TABLE", "uses_table_edges", "Metric", "PhysicalTable"),
        ("REFERS_COLUMN", "refers_column_edges", "Metric", "Col"),
        ("DERIVED_FROM", "derived_from_edges", "Metric", "Metric"),
        ("DIMENSION_USED", "dimension_used_edges", "Metric", "Dimension"),
        ("SUPERSEDES", "supersedes_edges", "Metric", "Metric"),
    )
    for edge_type, attribute, start_label, end_label in specs:
        source = getattr(loader, attribute)
        if source.empty:
            continue
        edge = source.copy()
        start_col = f":START_ID({start_label})"
        end_col = f":END_ID({end_label})"
        edge[start_col] = [ids[start_label][i] for i in edge[start_col]]
        edge[end_col] = [ids[end_label][i] for i in edge[end_col]]
        expected[edge_type] = edge
    return expected


def _original_edges(loader):
    return {
        edge_type: getattr(loader, attribute).copy(deep=True)
        for edge_type, attribute in EDGE_ATTRIBUTES.items()
    }


def _assert_edge_contract(actual, expected):
    assert list(actual) == list(expected)
    for edge_type, expected_frame in expected.items():
        actual_frame = actual[edge_type]
        assert list(actual_frame.columns) == list(expected_frame.columns)
        assert actual_frame.dtypes.equals(expected_frame.dtypes)
        assert list(actual_frame.index) == list(expected_frame.index)
        pd.testing.assert_frame_equal(
            actual_frame, expected_frame, check_dtype=True, check_index_type=True
        )


def _assert_original_edges_unchanged(loader, originals):
    for edge_type, attribute in EDGE_ATTRIBUTES.items():
        pd.testing.assert_frame_equal(getattr(loader, attribute), originals[edge_type])


def test_step_metric_export_remaps_all_edges_without_mutating_loader(
    tmp_path, monkeypatch
):
    tables, columns = _node_frames()
    loader = _metric_edges()
    originals = _original_edges(loader)
    repo = _CaptureRepo(tables, columns)
    monkeypatch.setattr(steps, "MetricLoader", lambda *args, **kwargs: loader)

    assert steps.step_metric_export(tmp_path / "out", "unused.json", repo=repo) is True

    ids = _ids(tables, columns, loader)
    expected = _expected_edges(loader, ids)
    assert list(repo.captured) == ["Metric", "Dimension", *EDGE_ATTRIBUTES]
    _assert_edge_contract(
        {k: v for k, v in repo.captured.items() if k not in ("Metric", "Dimension")},
        expected,
    )
    assert repo.applied is repo.captured
    assert repo.exported is True
    _assert_original_edges_unchanged(loader, originals)


def test_make_csv_remaps_all_edges_and_preserves_file_order(
    tmp_path, monkeypatch, capsys
):
    tables, columns = _node_frames()
    loader = _metric_edges()
    originals = _original_edges(loader)
    metadata_export = _install_legacy(monkeypatch, tables, columns, loader)

    metadata_export.make_csv(
        output=tmp_path,
        db="mysql://x",
        workspace_uuid="ws",
        datasource_file=_write_datasources_file(tmp_path),
        metric_file="unused.json",
    )

    ids = _ids(tables, columns, loader)
    expected = _expected_edges(loader, ids)
    actual = {
        edge_type: pd.read_csv(tmp_path / f"{edge_type}.csv") for edge_type in expected
    }
    _assert_edge_contract(actual, expected)
    _assert_original_edges_unchanged(loader, originals)
    pd.testing.assert_frame_equal(
        pd.read_csv(tmp_path / "HAS_COLUMN.csv"),
        pd.DataFrame(
            {
                ":START_ID(PhysicalTable)": [ids["PhysicalTable"][0]] * 2,
                ":END_ID(Col)": ids["Col"],
            }
        ),
    )
    usage = "falkordb-bulk-insert {GRAPH} " + "  ".join(
        prefix + " " + str(tmp_path / filename) for prefix, filename in BULK_FILES
    )
    assert capsys.readouterr().out.strip().splitlines()[-1] == usage


def test_make_csv_assigns_all_node_ids_before_writing_any_csv(tmp_path, monkeypatch):
    tables, columns = _node_frames()
    metadata_export = _install_legacy(monkeypatch, tables, columns)
    calls = []

    def failing_assign(df, node_type, key_col):
        calls.append(node_type)
        if node_type == "Col":
            raise ValueError("stop")

    monkeypatch.setattr(metadata_export, "assign_node_ids", failing_assign)
    with pytest.raises(ValueError, match="stop"):
        metadata_export.make_csv(
            output=tmp_path,
            db="mysql://x",
            workspace_uuid="ws",
            datasource_file=_write_datasources_file(tmp_path),
        )

    assert calls == ["PhysicalTable", "Col"]
    assert not (tmp_path / "PhysicalTable.csv").exists()


def test_metric_edge_invalid_index_keeps_step_error_boundary(tmp_path, monkeypatch):
    tables, columns = _node_frames()
    loader = _metric_edges()
    loader.uses_table_edges.loc[0, ":START_ID(Metric)"] = 99
    repo = _CaptureRepo(tables, columns)
    monkeypatch.setattr(steps, "MetricLoader", lambda *args, **kwargs: loader)

    assert steps.step_metric_export(tmp_path / "out", "unused.json", repo=repo) is False
    assert repo.captured is None
    assert repo.applied is None
    assert repo.exported is False


def test_metric_edge_invalid_index_keeps_legacy_error_boundary(
    tmp_path, monkeypatch, capsys
):
    tables, columns = _node_frames()
    loader = _metric_edges()
    loader.uses_table_edges.loc[0, ":START_ID(Metric)"] = 99
    metadata_export = _install_legacy(monkeypatch, tables, columns, loader)

    metadata_export.make_csv(
        output=tmp_path,
        db="mysql://x",
        workspace_uuid="ws",
        datasource_file=_write_datasources_file(tmp_path),
        metric_file="unused.json",
    )

    captured = capsys.readouterr().out
    assert "警告: 无法加载指标定义文件: list index out of range" in captured
    assert not (tmp_path / "USES_TABLE.csv").exists()
    assert not (tmp_path / "REFERS_COLUMN.csv").exists()
    assert captured.strip().splitlines()[-1].startswith("falkordb-bulk-insert {GRAPH}")


@pytest.mark.parametrize("loader_name", ["step", "legacy"])
def test_empty_metric_edges_are_not_emitted(tmp_path, monkeypatch, loader_name):
    tables, columns = _node_frames()
    loader = _metric_edges()
    loader.refers_column_edges = loader.refers_column_edges.iloc[0:0].copy()
    loader.supersedes_edges = loader.supersedes_edges.iloc[0:0].copy()
    originals = _original_edges(loader)

    if loader_name == "step":
        repo = _CaptureRepo(tables, columns)
        monkeypatch.setattr(steps, "MetricLoader", lambda *args, **kwargs: loader)
        assert (
            steps.step_metric_export(tmp_path / "out", "unused.json", repo=repo) is True
        )
        assert list(repo.captured) == [
            "Metric",
            "Dimension",
            "USES_TABLE",
            "DERIVED_FROM",
            "DIMENSION_USED",
        ]
    else:
        metadata_export = _install_legacy(monkeypatch, tables, columns, loader)
        metadata_export.make_csv(
            output=tmp_path,
            db="mysql://x",
            workspace_uuid="ws",
            datasource_file=_write_datasources_file(tmp_path),
            metric_file="unused.json",
        )
        assert not (tmp_path / "REFERS_COLUMN.csv").exists()
        assert not (tmp_path / "SUPERSEDES.csv").exists()
        for edge_type in ("USES_TABLE", "DERIVED_FROM", "DIMENSION_USED"):
            assert (tmp_path / f"{edge_type}.csv").exists()
    _assert_original_edges_unchanged(loader, originals)
