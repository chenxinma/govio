"""build_metric_sql golden 逐字节锁定测试

锁定 `sql build` 生成端输出（含错误文案），供 A6 重构前后比对：
任何字节变化都会在此失败。golden 内容取自重构前实现（2026-12 round8）。
"""

import pytest

from govio.core.sql_builder import build_metric_sql

GOLDEN_ATOMIC_DIMS = (
    "WITH\natomic_income_bill_monthly AS (\n  SELECT\n    sales_dept,\n"
    "    SUM(bill_income_amt) AS bill_income_amt\n  FROM dws.income_bill_monthly\n"
    "  WHERE report_ym = '2026-05' AND sales_unit = '华东区'\n  GROUP BY sales_dept\n)\n"
    "\nSELECT\n  sales_dept,\n  bill_income_amt AS metric_value,\n"
    "  '当月账单收入' AS metric_name\nFROM atomic_income_bill_monthly\n"
    "ORDER BY metric_value DESC\nLIMIT 10"
)

GOLDEN_ATOMIC_PLAIN = (
    "WITH\natomic_income_bill_monthly AS (\n  SELECT\n"
    "    bill_income_amt AS bill_income_amt\n  FROM dws.income_bill_monthly\n"
    "  WHERE report_ym = '2026-05'\n)\n\nSELECT\n  bill_income_amt AS metric_value,\n"
    "  '当月账单收入' AS metric_name\nFROM atomic_income_bill_monthly\nLIMIT 100"
)

GOLDEN_DERIVED = (
    "WITH\natomic_signed_monthly AS (\n  SELECT\n    signed_amt AS signed_amt\n"
    "  FROM dws.signed_monthly\n  WHERE report_ym = '2026-05'\n),\n"
    "atomic_income_bill_monthly AS (\n  SELECT\n    bill_income_amt AS bill_income_amt\n"
    "  FROM dws.income_bill_monthly\n  WHERE report_ym = '2026-05'\n),\n"
    "derived_book_to_bill AS (\n  SELECT\n    t.signed_amt / t.bill_income_amt AS book_to_bill\n"
    "  FROM atomic_signed_monthly\n)\n\nSELECT\n  *\n"
    "FROM (SELECT NULL AS dim_key, signed_amt AS metric_value, '签约额' AS metric_name"
    " FROM atomic_signed_monthly UNION ALL SELECT NULL AS dim_key,"
    " bill_income_amt AS metric_value, '账单收入' AS metric_name"
    " FROM atomic_income_bill_monthly UNION ALL SELECT NULL AS dim_key,"
    " book_to_bill AS metric_value, '签约覆盖率' AS metric_name"
    " FROM derived_book_to_bill) t\nLIMIT 100"
)

GOLDEN_MULTI_UNION = (
    "WITH\natomic_income_bill_monthly AS (\n  SELECT\n"
    "    bill_income_amt AS bill_income_amt\n  FROM dws.income_bill_monthly\n"
    "  WHERE report_ym = '2026-05'\n),\natomic_signed_monthly AS (\n  SELECT\n"
    "    signed_amt AS signed_amt\n  FROM dws.signed_monthly\n  WHERE report_ym = '2026-05'\n)\n"
    "\nSELECT\n  *\nFROM (SELECT NULL AS dim_key, bill_income_amt AS metric_value,"
    " '账单收入' AS metric_name FROM atomic_income_bill_monthly UNION ALL"
    " SELECT NULL AS dim_key, signed_amt AS metric_value, '签约额' AS metric_name"
    " FROM atomic_signed_monthly) t\nLIMIT 100"
)

GOLDEN_CTE_REFS = (
    "WITH\nexisting_df AS (SELECT * FROM tmp),\natomic_income_bill_monthly AS (\n  SELECT\n"
    "    bill_income_amt AS bill_income_amt\n  FROM dws.income_bill_monthly\n"
    "  WHERE report_ym = '2026-05'\n)\n\nSELECT\n  bill_income_amt AS metric_value,\n"
    "  '当月账单收入' AS metric_name\nFROM atomic_income_bill_monthly\nLIMIT 100"
)

GOLDEN_ACTUAL_COLUMN = (
    "WITH\natomic_income_bill_monthly AS (\n  SELECT\n    amt_raw AS bill_income_amt\n"
    "  FROM dws.income_bill_monthly\n  WHERE ym = '2026-05'\n)\n\nSELECT\n"
    "  bill_income_amt AS metric_value,\n  '当月账单收入' AS metric_name\n"
    "FROM atomic_income_bill_monthly\nLIMIT 100"
)


def test_golden_atomic_with_dimensions_order_limit():
    sql = build_metric_sql(
        metrics=[
            {
                "code": "bill_income_amt",
                "name": "当月账单收入",
                "type": "原子",
                "source_table": "dws.income_bill_monthly",
            }
        ],
        dimensions=["sales_dept"],
        filters={"report_ym": "2026-05", "sales_unit": "华东区"},
        order_by="metric_value DESC",
        limit=10,
    )
    assert sql == GOLDEN_ATOMIC_DIMS


def test_golden_atomic_plain():
    sql = build_metric_sql(
        metrics=[
            {
                "code": "bill_income_amt",
                "name": "当月账单收入",
                "type": "原子",
                "source_table": "dws.income_bill_monthly",
            }
        ],
        filters={"report_ym": "2026-05"},
    )
    assert sql == GOLDEN_ATOMIC_PLAIN


def test_golden_derived_formula_resolved():
    sql = build_metric_sql(
        metrics=[
            {
                "code": "signed_amt",
                "name": "签约额",
                "type": "原子",
                "source_table": "dws.signed_monthly",
            },
            {
                "code": "bill_income_amt",
                "name": "账单收入",
                "type": "原子",
                "source_table": "dws.income_bill_monthly",
            },
            {
                "code": "book_to_bill",
                "name": "签约覆盖率",
                "type": "派生",
                "formula": "signed_amt / bill_income_amt",
            },
        ],
        filters={"report_ym": "2026-05"},
    )
    assert sql == GOLDEN_DERIVED


def test_golden_multi_metric_union_all():
    sql = build_metric_sql(
        metrics=[
            {
                "code": "bill_income_amt",
                "name": "账单收入",
                "type": "原子",
                "source_table": "dws.income_bill_monthly",
            },
            {
                "code": "signed_amt",
                "name": "签约额",
                "type": "原子",
                "source_table": "dws.signed_monthly",
            },
        ],
        filters={"report_ym": "2026-05"},
    )
    assert sql == GOLDEN_MULTI_UNION


def test_golden_cte_refs_injection():
    sql = build_metric_sql(
        metrics=[
            {
                "code": "bill_income_amt",
                "name": "当月账单收入",
                "type": "原子",
                "source_table": "dws.income_bill_monthly",
            }
        ],
        filters={"report_ym": "2026-05"},
        cte_refs={"existing_df": "SELECT * FROM tmp"},
    )
    assert sql == GOLDEN_CTE_REFS


def test_golden_actual_column_and_time_column():
    sql = build_metric_sql(
        metrics=[
            {
                "code": "bill_income_amt",
                "name": "当月账单收入",
                "type": "原子",
                "source_table": "dws.income_bill_monthly",
                "actual_column": "amt_raw",
                "time_column": "ym",
            }
        ],
        filters={"ym": "2026-05"},
    )
    assert sql == GOLDEN_ACTUAL_COLUMN


def test_golden_error_messages_byte_locked():
    """错误文案逐字节锁定（CLI stderr 契约）"""
    with pytest.raises(ValueError) as exc_empty:
        build_metric_sql(metrics=[])
    assert str(exc_empty.value) == "至少需要一个指标"

    with pytest.raises(ValueError) as exc_ym:
        build_metric_sql(
            metrics=[
                {
                    "code": "bill_income_amt",
                    "name": "当月账单收入",
                    "type": "原子",
                    "source_table": "dws.income_bill_monthly",
                }
            ],
            filters={},
        )
    assert str(exc_ym.value) == (
        "指标 bill_income_amt 的来源表包含 report_ym 字段，"
        "该字段为必须过滤条件（拉链表不同时期数据不可合并）。"
        '请在 filters 中指定 report_ym，如 {"report_ym": "最新年月"}'
    )

    with pytest.raises(ValueError) as exc_type:
        build_metric_sql(
            metrics=[
                {
                    "code": "m1",
                    "name": "未知类型",
                    "type": "unknown",
                    "source_table": "dws.t",
                }
            ],
            filters={"report_ym": "2026-05"},
        )
    assert str(exc_type.value) == "指标类型必须为'原子'或'派生'"
