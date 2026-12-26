"""非法 Cypher 错误文本清洗单点（govio.graph.error_text）单测

报文取自 2026-12-26 会话取证的真实 Ladybug 输出：保留字别名（AS desc）、
不存在的节点标签/边类型（Binder exception）与纯语法错误。
"""

from pathlib import Path

import pytest

from govio.graph.error_text import MAX_REASON_CHARS, describe_cypher_error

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
    """不存在的节点标签：Binder exception 原因 + 查标签/边类型的可操作提示"""
    reason, hint = describe_cypher_error(MISSING_LABEL_PAYLOAD)

    _assert_clean(reason)
    assert reason == "Binder exception: Table Metric does not exist."

    assert hint is not None
    assert "Metric" in hint
    assert "MATCH (n) RETURN DISTINCT label(n)" in hint
    assert "MATCH ()-[r]->() RETURN DISTINCT type(r)" in hint


def test_missing_edge_payload_same_hint_path():
    """不存在的边类型：与节点标签同一条 Binder 提示路径"""
    reason, hint = describe_cypher_error(MISSING_EDGE_PAYLOAD)

    _assert_clean(reason)
    assert reason == "Binder exception: Table RELATES_TO does not exist."
    assert hint is not None
    assert "RELATES_TO" in hint
    assert "type(r)" in hint


def test_schema_path_only_mentioned_when_reachable(tmp_path: Path):
    """schema.md 可达才在提示里给出路径；不可达时不提（提示仍可操作）"""
    missing = tmp_path / "nope" / "schema.md"
    _, hint_absent = describe_cypher_error(MISSING_EDGE_PAYLOAD, schema_path=missing)
    assert hint_absent is not None
    assert "schema.md" not in hint_absent

    absent_by_default, _ = describe_cypher_error(MISSING_EDGE_PAYLOAD)
    assert "schema.md" not in absent_by_default

    schema = tmp_path / "schema.md"
    schema.write_text("# schema", encoding="utf-8")
    _, hint_present = describe_cypher_error(MISSING_EDGE_PAYLOAD, schema_path=schema)
    assert hint_present is not None
    assert schema.as_posix() in hint_present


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
    """offset 单独成行时补回原因（Ladybug 版本文案差异的宽容路径）"""
    reason, _ = describe_cypher_error(
        "Generated Cypher Statement is not valid\n"
        "Parser exception: something odd\n"
        "detail (line: 3, offset: 222)\n"
        "   ^^^"
    )
    assert reason == "Parser exception: something odd (offset: 222)"
    _assert_clean(reason)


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
