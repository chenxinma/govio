"""指标语义共享声明（core.sql_builder 与 metadata.caliber 共用）

落根级模块（errors.py / fsutil.py 先例）：core 与 metadata 都从根级 import，
不产生 core↔metadata 反向边（import-linter 契约）。

- 时间过滤约束：拉链表不同时期数据不可合并——sql build 强制校验
  （`sql_builder._check_report_ym_required`）与 caliber 的 time_scope 期望
  （`_compare_time_scope`）读同一声明，不再各自推断；
- 指标类型词汇：`metric_schema.json` enum（"atomic"/"derived"）为内部统一词表，
  parse 层双向映射接受 query.json 中文值（"原子"/"派生"），对外契约不变。
"""

# 强制过滤的时间列（拉链表）：不同时期数据不可合并，查询必须显式限定
MUST_FILTER_TIME_COLUMNS = frozenset({"report_ym"})
# 指标默认时间列（query.json 的 time_column 省略时取此值）
DEFAULT_TIME_COLUMN = "report_ym"

# 指标类型内部统一词表（锚定 metric_schema.json enum）
METRIC_TYPE_ATOMIC = "atomic"
METRIC_TYPE_DERIVED = "derived"

# type 词汇双向映射（parse 层互相接受）；未知值原样返回，由既有校验报错
_METRIC_TYPE_ALIASES = {
    "原子": METRIC_TYPE_ATOMIC,
    "atomic": METRIC_TYPE_ATOMIC,
    "派生": METRIC_TYPE_DERIVED,
    "derived": METRIC_TYPE_DERIVED,
}


def parse_metric_type(value: object) -> object:
    """指标类型词汇归一：中英文互相接受，内部统一为 metric_schema 词表

    Args:
        value: query.json / MetricInfo 侧的 type 原值

    Returns:
        归一后的类型值；未知值（含非字符串）原样返回，由调用方既有校验报错
    """
    if isinstance(value, str):
        return _METRIC_TYPE_ALIASES.get(value, value)
    return value
