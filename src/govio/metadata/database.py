import textwrap
from abc import ABC, abstractmethod

import pandas as pd
from sqlalchemy import create_engine

from .datasource import qualify, resolve_datasource

TABLE_OUTPUT_COLUMNS: tuple[str, ...] = (
    "full_table_name",
    "schema",
    "table_name",
    "name",
    "data_entity_type",
    "database_name",
)
COLUMN_OUTPUT_COLUMNS: tuple[str, ...] = (
    "column",
    "column_name",
    "name",
    "full_table_name",
    "data_entity_type",
    "dtype",
    "size",
    "precision",
    "scale",
    "order_no",
    "data_type",
)


class MetadataLoader(ABC):
    """Abstract base class for metadata loaders.

    All metadata loaders must implement load_tables() and load_columns().
    The PhysicalTable and Col properties delegate to these methods.
    """

    @abstractmethod
    def load_tables(self) -> pd.DataFrame: ...

    @abstractmethod
    def load_columns(self) -> pd.DataFrame: ...

    def close(self) -> None:  # noqa: B027 - 默认无持久连接，子类按需覆写
        """释放底层连接（无持久连接的加载器无需覆写）"""

    @property
    def PhysicalTable(self) -> pd.DataFrame:
        return self.load_tables()

    @property
    def Col(self) -> pd.DataFrame:
        return self.load_columns()


class TDSLoader(MetadataLoader):
    def __init__(
        self,
        db: str,
        workspace_uuid: str,
        schema_limits: list[str] | None = None,
        datasource_map: dict[str, str] | None = None,
    ) -> None:
        self.engine = create_engine(db)
        self.workspace_uuid = workspace_uuid
        self.datasource_map = datasource_map

        if schema_limits:
            self.schema_str = "'" + "','".join(schema_limits) + "'"
        else:
            self.schema_str = None

    def _convert_data_type(self, row: pd.Series) -> str:
        """根据数据库类型和字段属性转换数据类型

        针对Oracle列类型进行特殊处理，将其转换为标准SQL数据类型格式

        Args:
            row: 包含列信息的Pandas Series

        Returns:
            str: 转换后的标准数据类型字符串
        """
        # 非Oracle列直接返回原始类型
        if row["data_entity_type"] != "ORACLE_COLUMN":
            return row["dtype"]  # pyright: ignore[reportReturnType]

        _dtype = row["dtype"]
        # 处理字符串类型
        if _dtype in ["NVARCHAR2", "VARCHAR2", "VARCHAR"]:
            return f"varchar({row['size']})"
        if _dtype == "CHAR":  # type: ignore
            return f"char({row['size']})"

        # 处理数值类型
        if _dtype == "NUMBER":  # type: ignore
            if row["scale"] > 0:  # type: ignore
                return f"decimal({row['precision']}, {row['scale']})"
            if row["precision"] == 0:  # type: ignore
                return "decimal(38,20)"
            return f"decimal({row['precision']})"

        # 其他类型转为小写
        return str(_dtype).lower()

    def load_columns(self) -> pd.DataFrame:
        """从数据库加载列元数据

        Returns:
            pd.DataFrame: 包含列信息、数据类型的DataFrame
        """
        sql = textwrap.dedent(f"""
            select
                concat(d.name, ".", t.name, ".", c.name) as "column",
                c.name as "column_name",
                IFNULL(c.comment, c.name) as "name",
                concat(d.name, ".", t.name) as "full_table_name",
                c.data_entity_type,
                c.type as "dtype",
                c.length as "size",
                c.`precision`,
                c.scale ,
                c.`order` as "order_no"
            from connector_foundation1.database_table_column c
            inner join connector_foundation1.database_table t
            on c.database_table_id = t.id
            inner join connector_foundation1.`database` d
            on t.database_id = d.id
            inner join connector_foundation1.datasource d2 
            on	d.service_id = d2.connection_uuid
            where 
                d.name in ({self.schema_str})
            and (
                t.data_entity_type <> 'ORACLE_TABLE' or 
                (t.data_entity_type = 'ORACLE_TABLE' and d.owner=d.name )
                )
            and t.is_deleted = 0
            and c.is_deleted = 0
            and d2.tenant = 'TDH'
            and d2.workspace_uuid ='{self.workspace_uuid}'
            """)

        df_columns = (
            pd.read_sql(sql, self.engine)
            .fillna(0)
            .astype(
                dtype={
                    "size": "int",
                    "precision": "int",
                    "scale": "int",
                    "order_no": "int",
                }
            )
        )
        # 转换数据类型
        df_columns["data_type"] = df_columns.apply(self._convert_data_type, axis=1)

        self._qualify_columns(df_columns)
        return df_columns

    def _qualify_columns(self, df_columns: pd.DataFrame) -> None:
        """就地把 column / full_table_name 改为带数据源前缀的全限定标识"""
        if self.datasource_map is None:
            return
        ftn_list = []
        col_list = []
        for ftn, col in zip(
            df_columns["full_table_name"], df_columns["column"], strict=False
        ):
            schema = str(ftn).split(".", 1)[0]
            ds_name = resolve_datasource(schema, self.datasource_map)
            ftn_list.append(qualify(ds_name, str(ftn)))
            col_list.append(qualify(ds_name, str(col)))
        df_columns["full_table_name"] = ftn_list
        df_columns["column"] = col_list

    def load_tables(self) -> pd.DataFrame:
        """从数据库加载表元数据

        Returns:
            pd.DataFrame: 包含表信息的DataFrame
        """
        sql = textwrap.dedent(f"""
                select 
                    concat(d.name, ".", t.name) full_table_name,
                    d.name "schema",
                    t.name table_name,
                    IFNULL(t.comment, t.name) name,
                    t.data_entity_type,
                    d2.name database_name
                from connector_foundation1.database_table t
                inner join connector_foundation1.`database` d
                on t.database_id = d.id
                inner join connector_foundation1.datasource d2 
                on	d.service_id = d2.connection_uuid
                where 
                    d.name in ({self.schema_str})
                and (
                    t.data_entity_type <> 'ORACLE_TABLE' or 
                    (t.data_entity_type = 'ORACLE_TABLE' and d.owner=d.name )
                    )
                and t.is_deleted = 0
                and d2.tenant = 'TDH'
                and d2.workspace_uuid ='{self.workspace_uuid}'
            """)
        df_tables = pd.read_sql(sql, self.engine)

        if self.datasource_map is not None:
            df_tables["full_table_name"] = [
                qualify(
                    resolve_datasource(str(schema), self.datasource_map),
                    str(ftn),
                )
                for schema, ftn in zip(
                    df_tables["schema"], df_tables["full_table_name"], strict=False
                )
            ]

        return df_tables


# Backward compatibility alias
DatabaseLoader = TDSLoader
