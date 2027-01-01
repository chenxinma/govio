import duckdb
import pytest

from govio.metadata.database import MetadataLoader
from govio.metadata.duckdb_loader import DuckDBLoader


@pytest.fixture
def sample_duckdb(tmp_path):
    """Create a sample DuckDB with test tables and columns."""
    db_path = str(tmp_path / "test.duckdb")
    conn = duckdb.connect(db_path)
    conn.execute("CREATE SCHEMA IF NOT EXISTS test_schema")
    conn.execute("""
        CREATE TABLE test_schema.users (
            id INTEGER,
            name VARCHAR
        )
    """)
    conn.execute("COMMENT ON TABLE test_schema.users IS '用户表'")
    conn.execute("COMMENT ON COLUMN test_schema.users.id IS '用户ID'")
    conn.execute("COMMENT ON COLUMN test_schema.users.name IS '用户名'")
    conn.execute("""
        CREATE TABLE test_schema.orders (
            order_id INTEGER,
            amount DECIMAL(10,2)
        )
    """)
    conn.close()
    return db_path


def test_duckdb_loader_is_metadata_loader(sample_duckdb):
    """DuckDBLoader is a subclass of MetadataLoader."""
    loader = DuckDBLoader(sample_duckdb, ["test_schema"])
    assert isinstance(loader, MetadataLoader)


def test_duckdb_loader_load_tables(sample_duckdb):
    """DuckDBLoader loads tables with expected columns."""
    loader = DuckDBLoader(sample_duckdb, ["test_schema"])
    df = loader.load_tables()
    assert len(df) == 2
    assert "full_table_name" in df.columns
    assert "schema" in df.columns
    assert "table_name" in df.columns
    assert "name" in df.columns
    assert "data_entity_type" in df.columns
    assert all(df["data_entity_type"] == "DUCKDB_TABLE")


def test_duckdb_loader_load_columns(sample_duckdb):
    """DuckDBLoader loads columns with expected structure."""
    loader = DuckDBLoader(sample_duckdb, ["test_schema"])
    df = loader.load_columns()
    assert len(df) == 4
    assert "column" in df.columns
    assert "column_name" in df.columns
    assert "name" in df.columns
    assert "full_table_name" in df.columns
    assert "data_entity_type" in df.columns
    assert "dtype" in df.columns
    assert "data_type" in df.columns
    assert all(df["data_entity_type"] == "DUCKDB_COLUMN")


def test_duckdb_loader_properties(sample_duckdb):
    """PhysicalTable and Col properties work."""
    loader = DuckDBLoader(sample_duckdb, ["test_schema"])
    assert len(loader.PhysicalTable) == 2
    assert len(loader.Col) == 4


def test_duckdb_loader_table_comments(sample_duckdb):
    """Table comments are loaded correctly."""
    loader = DuckDBLoader(sample_duckdb, ["test_schema"])
    df = loader.load_tables()
    users_row = df[df["table_name"] == "users"].iloc[0]
    assert users_row["name"] == "用户表"


def test_duckdb_loader_column_comments(sample_duckdb):
    """Column comments are loaded correctly."""
    loader = DuckDBLoader(sample_duckdb, ["test_schema"])
    df = loader.load_columns()
    id_row = df[df["column_name"] == "id"].iloc[0]
    assert id_row["name"] == "用户ID"


def test_duckdb_loader_frame_contract_with_datasource(sample_duckdb):
    """DuckDB 表/列帧保持列序、dtype、索引和 datasource 全限定。"""
    loader = DuckDBLoader(sample_duckdb, ["test_schema"], "ds")

    table_df = loader.load_tables()
    column_df = loader.load_columns()

    assert list(table_df.index) == [0, 1]
    assert table_df.dtypes.astype(str).tolist() == ["object"] * 6
    assert list(column_df.index) == [0, 1, 2, 3]
    assert column_df.dtypes.astype(str).to_dict() == {
        "column": "object",
        "column_name": "object",
        "name": "object",
        "full_table_name": "object",
        "data_entity_type": "object",
        "dtype": "object",
        "size": "int32",
        "precision": "int32",
        "scale": "int32",
        "order_no": "int32",
        "data_type": "object",
    }
    assert set(table_df["full_table_name"]) == {
        "ds.test_schema.users",
        "ds.test_schema.orders",
    }
    assert set(column_df["column"]) == {
        "ds.test_schema.users.id",
        "ds.test_schema.users.name",
        "ds.test_schema.orders.order_id",
        "ds.test_schema.orders.amount",
    }


def test_duckdb_loader_list_schemas(sample_duckdb):
    """list_schemas 返回用户 schema 及表数量，排除 DuckDB 内部 schema。"""
    schemas = dict(DuckDBLoader(sample_duckdb, []).list_schemas())
    assert schemas["test_schema"] == 2
    assert schemas.get("main", 0) == 0
    assert "information_schema" not in schemas
    assert "pg_catalog" not in schemas


def test_duckdb_loader_list_schemas_ignores_schemas_arg(sample_duckdb):
    """list_schemas 列出全部可导入 schema，不受构造参数限制。"""
    assert (
        dict(DuckDBLoader(sample_duckdb, ["nope"]).list_schemas())["test_schema"] == 2
    )


def test_duckdb_loader_unknown_schema_returns_empty(sample_duckdb):
    """未知 schema 返回空结果，由 CLI 层守卫负责报错。"""
    loader = DuckDBLoader(sample_duckdb, ["nope"])
    assert loader.load_tables().empty
    assert loader.load_columns().empty
