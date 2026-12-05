"""用户 SQL 只读防护

并发契约（docs/plans/2026-12-05-concurrency-locking-design.md）：
govio 对数据源（DuckDB / MySQL / PostgreSQL / Trino）**只读，永不写入**。
自由 SQL 在执行前经白名单校验，仅允许只读语句；会话级只读事务见
`observe_data.core.database`。

两层校验：
1. 首关键词白名单（SELECT/WITH/SHOW/DESCRIBE/EXPLAIN/VALUES 等）；
2. 词级黑名单扫描（注释与字符串字面量已屏蔽），拒绝 WITH 前缀夹带
   INSERT/UPDATE/DELETE/DDL 等写语句，fail-closed。
"""

from __future__ import annotations

import re

# 允许的只读语句首关键词（含 DuckDB FROM-first / TABLE 语法）
_READONLY_FIRST_KEYWORDS = frozenset(
    {
        "select",
        "with",
        "show",
        "describe",
        "desc",
        "explain",
        "values",
        "from",
        "table",
    }
)

# 词级黑名单（强写入标记；常见函数/列名如 replace/updated_at 不在其中）
_FORBIDDEN_WORDS_RE = re.compile(
    r"\b("
    r"insert|update|delete|merge|drop|create|alter|"
    r"attach|detach|pragma|vacuum|truncate|grant|revoke"
    r")\b",
    re.IGNORECASE,
)


def _mask_comments_and_strings(sql: str) -> str:
    """把注释替换为空格、引号字符串字面量替换为 ''（保留引号外结构）"""
    out: list[str] = []
    i, n = 0, len(sql)
    while i < n:
        if sql.startswith("--", i):
            j = sql.find("\n", i)
            out.append(" " if j < 0 else "\n")
            i = n if j < 0 else j + 1
        elif sql.startswith("/*", i):
            j = sql.find("*/", i + 2)
            out.append(" ")
            i = n if j < 0 else j + 2
        elif sql[i] in ("'", '"'):
            quote = sql[i]
            j = i + 1
            while j < n:
                if sql[j] == quote:
                    if j + 1 < n and sql[j + 1] == quote:
                        j += 2
                        continue
                    j += 1
                    break
                j += 1
            out.append("''")
            i = j
        else:
            out.append(sql[i])
            i += 1
    return "".join(out)


def ensure_readonly_sql(sql: str) -> str:
    """校验 SQL 为只读语句，返回原 SQL

    Args:
        sql: 用户 SQL（可含多语句，但每条都必须只读）

    Returns:
        str: 校验通过的原 SQL

    Raises:
        ValueError: SQL 为空，或含写入 / DDL / 维护语句
    """
    masked = _mask_comments_and_strings(sql)
    statements = [s.strip() for s in masked.split(";") if s.strip()]
    if not statements:
        raise ValueError("SQL 为空")
    for stmt in statements:
        first = stmt.lstrip("( ").split(None, 1)[0].lower()
        if first not in _READONLY_FIRST_KEYWORDS:
            raise ValueError(
                "数据源只读：仅允许 SELECT/WITH/SHOW/DESCRIBE/EXPLAIN/VALUES "
                f"等只读查询，拒绝语句: {sql.strip()[:60]}"
            )
        forbidden = _FORBIDDEN_WORDS_RE.search(stmt)
        if forbidden:
            raise ValueError(
                "数据源只读：语句中含写入 / DDL 关键字 "
                f"'{forbidden.group(0)}'，拒绝执行: {sql.strip()[:60]}"
            )
    return sql
