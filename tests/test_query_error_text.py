"""非法 Cypher 错误文本清洗单点（govio.graph.error_text）单测

报文取自 2026-12-26 会话取证的真实 Ladybug 输出：保留字别名（AS desc）、
不存在的节点标签/边类型（Binder exception）与纯语法错误。
"""

from pathlib import Path

import pytest

from govio.graph.error_text import (
    DEFAULT_SCHEMA_PATH,
    MAX_REASON_CHARS,
    describe_cypher_error,
)

# 真实报文：RETURN ... AS desc 撞 Ladybug/DuckDB 关键字，期望列表 100+ token
RESERVED_PAYLOAD = (
    "Generated Cypher Statement is not valid\n"
    "Parser exception: mismatched input 'desc' expecting {ADD, ALTER, ANALYZE, AS,"
    " ATTACH, BEGIN, BY, CALL, CHECKPOINT, COMMENT, COMMIT, CONTAINS, COPY, COUNT,"
    " CYCLE, DATABASE, DELETE, DETACH, DROP, EXPLAIN, EXPORT, EXTENSION, FROM, FORCE,"
    " GRAPH, IMPORT, IF, INCREMENT, IS, KEY, LIMIT, LOAD, LOGICAL, MATCH, MAXVALUE,"
    " MERGE, MINVALUE, NO, NODE, PROJECT, READ, REL, RENAME, RETURN, ROLLBACK,"
    " SEQUENCE, SET, START, STRUCT, TO, TRANSACTION, TYPE, UNINSTALL, UPDATE, USE,"
    " WRITE, YIELD, USER, PASSWORD, ROLE, MAP, DECIMAL, L_SKIP, HexLetter,"
    " UnescapedSymbolicName, EscapedSymbolicName} (line: 1, offset: 41)\n"
    '"MATCH (t:PhysicalTable) RETURN t.name AS desc"\n'
    "                                          ^^^^"
)

# 真实报文：MATCH (m:Metric) / MATCH ()-[r:RELATES_TO]->() 标签/边类型不存在
MISSING_LABEL_PAYLOAD = (
    "Generated Cypher Statement is not valid\n"
    "Binder exception: Table Metric does not exist."
)
MISSING_EDGE_PAYLOAD = (
    "Generated Cypher Statement is not valid\n"
    "Binder exception: Table RELATES_TO does not exist."
)

# 真实报文：括号不配对，纯语法错误（无保留字、无 Binder）
SYNTAX_PAYLOAD = (
    "Generated Cypher Statement is not valid\n"
    "Parser exception: Invalid input <MATCH (n RETURN>: expected rule oC_SingleQuery"
    " (line: 1, offset: 9)\n"
    '"MATCH (n RETURN n"\n'
    "          ^^^^^^"
)

NOISE_MARKERS = (
    "Traceback (most recent call last)",
    'File "',
    "Generated Cypher Statement is not valid",
)


def _assert_clean(reason: str) -> None:
    """原因恒为单行、不含栈帧/包裹行、不超长"""
    assert reason
    assert "\n" not in reason
    assert len(reason) <= MAX_REASON_CHARS
    for marker in NOISE_MARKERS:
        assert marker not in reason


def test_reserved_word_payload_keeps_category_offset_and_folds_expecting_list():
    """保留字别名：原因保留 Parser exception 与 offset，折叠超长期望列表，提示改别名"""
    reason, hint = describe_cypher_error(RESERVED_PAYLOAD)

    _assert_clean(reason)
    assert reason.startswith("Parser exception: mismatched input 'desc'")
    assert "offset: 41" in reason
    # 100+ token 期望列表折叠为 …，不再刷屏
    assert "expecting {ADD, ALTER, ANALYZE, AS, ATTACH, BEGIN, …}" in reason
    assert "UnescapedSymbolicName" not in reason
    assert len(reason) < 200

    assert hint is not None
    assert "保留字" in hint
    assert "order_desc" in hint  # 改别名的可操作示例
    assert "`desc`" in hint  # 反引号包裹的可操作示例


def test_missing_label_payload_points_to_label_and_type_probes():
    """不存在的节点标签：Binder exception 原因 + Ladybug 方言的标签/边类型探针提示"""
    reason, hint = describe_cypher_error(MISSING_LABEL_PAYLOAD, backend="ladybug")

    _assert_clean(reason)
    assert reason == "Binder exception: Table Metric does not exist."

    assert hint is not None
    assert "Metric" in hint
    assert "MATCH (n) RETURN DISTINCT label(n) AS label" in hint
    assert "MATCH ()-[r]->() RETURN DISTINCT label(r) AS type" in hint
    # Ladybug 无 type(r)（Catalog exception: function TYPE does not exist），不能提示它
    assert "type(r)" not in hint


def test_missing_edge_payload_same_hint_path():
    """不存在的边类型：与节点标签同一条 Binder 提示路径"""
    reason, hint = describe_cypher_error(MISSING_EDGE_PAYLOAD, backend="ladybug")

    _assert_clean(reason)
    assert reason == "Binder exception: Table RELATES_TO does not exist."
    assert hint is not None
    assert "RELATES_TO" in hint
    assert "label(r)" in hint


def test_falkordb_backend_uses_labels_and_type_probes():
    """FalkorDB 方言：节点 labels(n)、边 type(r)（按 falkordb_graph.py 参考实现）"""
    _reason, hint = describe_cypher_error(MISSING_EDGE_PAYLOAD, backend="falkordb")

    assert hint is not None
    assert "MATCH (n) RETURN DISTINCT labels(n) AS label" in hint
    assert "MATCH ()-[r]->() RETURN DISTINCT type(r) AS type" in hint
    assert "label(n)" not in hint
    assert "label(r)" not in hint


def test_unknown_backend_gives_backend_neutral_hint_without_cypher():
    """后端未知（backend=None）：不给可能报错的 Cypher，只给后端无关措辞 + schema.md"""
    _reason, hint = describe_cypher_error(MISSING_EDGE_PAYLOAD)

    assert hint is not None
    assert "RELATES_TO" in hint
    assert "MATCH (" not in hint
    assert "label(n)" not in hint and "type(r)" not in hint
    assert DEFAULT_SCHEMA_PATH.as_posix() in hint


def test_schema_path_used_when_reachable_else_default_assets_path(tmp_path: Path):
    """schema.md：可达时指向实际路径，不可达时退到默认 assets 路径"""
    missing = tmp_path / "nope" / "schema.md"
    _, hint_fallback = describe_cypher_error(
        MISSING_EDGE_PAYLOAD, schema_path=missing, backend="ladybug"
    )
    assert hint_fallback is not None
    assert missing.as_posix() not in hint_fallback
    assert DEFAULT_SCHEMA_PATH.as_posix() in hint_fallback

    schema = tmp_path / "schema.md"
    schema.write_text("# schema", encoding="utf-8")
    _, hint_present = describe_cypher_error(
        MISSING_EDGE_PAYLOAD, schema_path=schema, backend="ladybug"
    )
    assert hint_present is not None
    assert schema.as_posix() in hint_present


PROPERTY_PAYLOAD = (
    "Generated Cypher Statement is not valid\n"
    "Binder exception: Cannot find property no_such_prop for t."
)


def test_missing_property_payload_hints_spelling_and_return_star():
    """不存在的属性：Binder 原因 + 属性名拼写/属性清单提示（Ladybug 实测可用写法）"""
    reason, hint = describe_cypher_error(PROPERTY_PAYLOAD, backend="ladybug")

    _assert_clean(reason)
    assert reason == "Binder exception: Cannot find property no_such_prop for t."

    assert hint is not None
    assert "属性名可能拼错" in hint
    assert "no_such_prop" in hint
    assert "t" in hint
    assert "schema.md" in hint
    # 实测 Ladybug 0.19 可执行：MATCH (n:<Label>) RETURN * LIMIT 1
    assert "RETURN * LIMIT 1" in hint


def test_missing_property_hint_without_backend_omits_cypher():
    """后端未知时不给 RETURN * 的 Cypher 写法（只留属性清单措辞）"""
    _reason, hint = describe_cypher_error(PROPERTY_PAYLOAD)

    assert hint is not None
    assert "属性名可能拼错" in hint
    assert "no_such_prop" in hint
    assert "RETURN *" not in hint


def test_syntax_error_payload_falls_back_to_generic_hint():
    """语法错误（非保留字、非 Binder）：保留 offset，提示走通用检查建议"""
    reason, hint = describe_cypher_error(SYNTAX_PAYLOAD)

    _assert_clean(reason)
    assert reason.startswith("Parser exception: Invalid input <MATCH (n RETURN>:")
    assert "offset: 9" in reason
    assert 'RETURN n"' not in reason  # Cypher 回显行不进原因
    assert hint is not None
    assert "MATCH/RETURN" in hint
    assert "GOVIO_DEBUG=1" in hint


def test_offset_from_following_line_is_appended():
    """位置单独成行时补回原因：line 与 offset 都保留（Ladybug 版本文案差异的宽容路径）"""
    reason, _ = describe_cypher_error(
        "Generated Cypher Statement is not valid\n"
        "Parser exception: something odd\n"
        "detail (line: 3, offset: 222)\n"
        "   ^^^"
    )
    assert reason == "Parser exception: something odd (line: 3, offset: 222)"
    _assert_clean(reason)


@pytest.mark.parametrize(
    "extra_line, expected",
    [
        ("detail (line: 3)", "Parser exception: something odd (line: 3)"),
        (
            "detail (line: 3, offset: 222)",
            "Parser exception: something odd (line: 3, offset: 222)",
        ),
        ("detail", "Parser exception: something odd"),
    ],
    ids=["line-only", "line-and-offset", "none"],
)
def test_offset_backfill_three_states(extra_line: str, expected: str):
    """位置补回三态：只有 line / line+offset / 都没有"""
    reason, _ = describe_cypher_error(
        f"Generated Cypher Statement is not valid\nParser exception: something odd\n{extra_line}"
    )
    assert reason == expected


def test_tilde_indicator_line_is_stripped_as_noise():
    """`~~~~~~` 指示符行同样算噪声（旧实现因要求含 `^` 而漏过滤）"""
    reason, _ = describe_cypher_error(
        "Generated Cypher Statement is not valid\n"
        "~~~~~~~\n"
        "Parser exception: Invalid input: expected a query (line: 1, offset: 0)"
    )
    assert (
        reason
        == "Parser exception: Invalid input: expected a query (line: 1, offset: 0)"
    )


def test_echo_line_before_error_does_not_become_reason():
    """Cypher 回显行即便排在错误之前也不进原因（整行引号包裹即视为噪声）"""
    reason, hint = describe_cypher_error(
        "Generated Cypher Statement is not valid\n"
        '"MATCH (n RETURN n"\n'
        "Parser exception: Invalid input <MATCH (n RETURN>: expected rule"
        " oC_SingleQuery (line: 1, offset: 9)"
    )
    _assert_clean(reason)
    assert reason.startswith("Parser exception: Invalid input <MATCH (n RETURN>")
    assert "MATCH (n RETURN n" not in reason
    assert hint is not None  # 回显被剔除后仍按语句错误给通用提示


@pytest.mark.parametrize(
    "token",
    [")", "<EOF>", " =>"],
    ids=["paren", "eof", "arrow"],
)
def test_mismatched_non_identifier_token_is_not_called_reserved_word(token: str):
    """非标识符 token（如 ')'、'<EOF>'）不给「可能是保留字」的荒谬建议"""
    reason, hint = describe_cypher_error(
        "Generated Cypher Statement is not valid\n"
        f"Parser exception: mismatched input '{token}' expecting {{...}} (line: 1, offset: 5)"
    )
    _assert_clean(reason)
    assert f"mismatched input '{token}'" in reason
    assert hint is not None
    assert "保留字" not in hint
    assert "GOVIO_DEBUG=1" in hint


def test_traceback_and_noise_lines_are_stripped_regardless_of_order():
    """乱序噪声行（栈帧/File/异常链文字）不进入原因，也不吃掉首个真错误"""
    reason, _ = describe_cypher_error(
        'File "D:/x/ladybug_graph.py", line 158, in query_with_columns\n'
        "Traceback (most recent call last):\n"
        "During handling of the above exception, another exception occurred:\n"
        "Generated Cypher Statement is not valid\n"
        "Binder exception: Table NoSuchLabel does not exist.\n"
        "The above exception was the direct cause of the following exception:"
    )
    assert reason == "Binder exception: Table NoSuchLabel does not exist."
    _assert_clean(reason)


def test_long_reason_truncated_but_keeps_offset_suffix():
    """超长原因截断为 … 但仍保住 offset（诊断位置不丢）"""
    filler = "garbage token, " * 40
    reason, _ = describe_cypher_error(
        "Generated Cypher Statement is not valid\n"
        f"Parser exception: {filler}(line: 1, offset: 222)"
    )
    _assert_clean(reason)
    assert reason.endswith("offset: 222)")
    assert "…" in reason


@pytest.mark.parametrize(
    "payload",
    [
        "",
        "Generated Cypher Statement is not valid\n",
        "Generated Cypher Statement is not valid\n\n",
    ],
    ids=["empty", "wrapper-only", "wrapper-blank"],
)
def test_wrapper_only_payload_yields_fallback_reason(payload: str):
    """包裹行之外无信息时给兜底原因（仍单行、非空、有通用提示）"""
    reason, hint = describe_cypher_error(payload)
    _assert_clean(reason)
    assert "未知错误" in reason
    assert hint is not None
    assert "GOVIO_DEBUG=1" in hint


def test_accepts_exception_object_and_string_equivalently():
    """异常对象与 str(exc) 走同一清洗结果"""
    from_exc = describe_cypher_error(ValueError(MISSING_EDGE_PAYLOAD))
    from_str = describe_cypher_error(MISSING_EDGE_PAYLOAD)
    assert from_exc == from_str
