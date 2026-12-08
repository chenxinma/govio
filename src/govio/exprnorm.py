"""表达式归一单点（core.sql_builder 与 metadata.caliber 共用）

落根级模块（errors.py / fsutil.py 先例）：core 与 metadata 都从根级 import，
不产生 core↔metadata 反向边（import-linter 契约）。

两个共享 helper 覆盖表达式文本的两侧归一：
- :func:`canonical_expr`：归一为可比口径（剥展示包装 → 去表/库限定 → 压空白 → 小写 → 剥尾随强转），
  供口径比对判定「不同写法实质相同」；
- :func:`resolve_formula_refs`：公式中指标引用补别名限定（`code` → `alias.code`），
  供 SQL 生成端解析派生指标公式。
"""

import re

# 展示层包装（不影响口径语义）：ROUND(x, n) / CAST(x AS t) / x::t
_DISPLAY_WRAP_RE = re.compile(
    r"^\s*(ROUND|CAST)\s*\((.*)\)\s*(?:::\s*[A-Za-z][A-Za-z0-9_ (),]*)?\s*$",
    re.IGNORECASE | re.DOTALL,
)
_QUALIFIER_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\s*\.\s*")
# 尾随类型强转（PostgreSQL `expr::numeric`），不影响口径语义
CAST_SUFFIX_RE = re.compile(r"::\s*[A-Za-z_][A-Za-z0-9_ (),\[\]]*$")


def _strip_display_wrapper(expr: str) -> str:
    """剥掉展示层包装：ROUND(x, 2) / CAST(x AS DECIMAL(18,2)) / x::int → x"""
    e = expr.strip()
    while True:
        m = _DISPLAY_WRAP_RE.match(e)
        if not m:
            return e
        inner = m.group(2)
        func = (m.group(1) or "").upper()
        if func == "ROUND":
            # 去 ROUND 的第二参数（精度），只留待舍入表达式
            depth, cut = 0, None
            for i, ch in enumerate(inner):
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                elif ch == "," and depth == 0:
                    cut = i
                    break
            if cut is not None:
                inner = inner[:cut]
        else:  # CAST(x AS type) → x
            parts = re.split(r"\s+AS\s+", inner, maxsplit=1, flags=re.IGNORECASE)
            if len(parts) == 2:
                inner = parts[0]
        e = inner.strip()


def canonical_expr(expr: str) -> str:
    """表达式规范化（用于「不同写法实质相同」的判定）：
    剥展示包装 → 去表/库限定 → 压空白 → 小写。

    `ROUND(SUM(f.amount), 2)` 与 `sum(amount)` 归一后相同；
    `SUM(f.amount * (1 - f.discount_pct/100))` 归一后不同（口径被修饰）。
    只做字面层归一（不做代数化简，避免误报）。
    """
    e = _strip_display_wrapper(expr)
    e = _QUALIFIER_RE.sub("", e)
    e = re.sub(r"\s+", "", e)
    e = e.lower()
    # `sum(amount)::numeric` 与 `sum(amount)` 同为展示层强转
    while CAST_SUFFIX_RE.search(e):
        e = CAST_SUFFIX_RE.sub("", e)
    return e


def resolve_formula_refs(formula: str, codes: list[str], alias: str = "t") -> str:
    """解析公式中的指标引用，逐个补别名限定（`code` → `alias.code`）

    Args:
        formula: 派生指标公式原文
        codes: 可引用的指标 code 列表（按序替换）
        alias: 引用别名（生成端 CTE 统一用 `t`）

    Returns:
        改写后的公式表达式
    """
    result = formula
    for code in codes:
        result = result.replace(code, f"{alias}.{code}")
    return result
