WITH
atomic_income_bill_monthly AS (
  SELECT
    sales_unit,
    sales_dept,
    SUM(income_amt) AS bill_income_amt
  FROM dws.income_bill_monthly
  WHERE report_ym = '2026-05'
  GROUP BY sales_unit, sales_dept
)

SELECT
  sales_unit,
  sales_dept,
  bill_income_amt AS metric_value,
  '当月账单收入' AS metric_name
FROM atomic_income_bill_monthly
ORDER BY bill_income_amt DESC
LIMIT 10
