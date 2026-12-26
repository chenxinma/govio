"""govio-cli query 回归用例

覆盖 Ladybug（Cypher）后端的查询输出契约、Unicode 安全、错误路径与配置校验。
FalkorDB 需要 Redis 服务，不在本套件内（见 README）。
"""

import json
import re
from pathlib import Path

# ---------------------------------------------------------------------------
# 输出契约解析
# ---------------------------------------------------------------------------


def _parse_summary(out: str) -> tuple[list[str], re.Match[str], list[dict]]:
    """解析 stdout 摘要行并读取 JSONL 结果文件

    Returns:
        tuple: (stdout 行列表, 摘要行正则匹配, 结果文件 records)
    """
    lines = out.strip().splitlines()
    m = re.match(
        r"Result output:\s*(.+?)\s+rows:\s*(\d+)\s+columns:\s+(\[.*\])", lines[0]
    )
    assert m, lines[0] if lines else "<空输出>"
    rows = [
        json.loads(line)
        for line in Path(m.group(1)).read_text(encoding="utf-8").splitlines()
    ]
    return lines, m, rows


# ---------------------------------------------------------------------------
# Ladybug 后端（Cypher）
# ---------------------------------------------------------------------------


def test_q06_ladybug_aliases_chinese_and_ascii_stdout(
    ladybug_db: Path, write_config, run_cli
) -> None:
    """Q06: RETURN 别名为列名；中文进文件、stdout 全 ASCII；小写 match 合法"""
    write_config(graph={"backend": "ladybug", "ladybug": {"db_path": str(ladybug_db)}})
    code, out, _err = run_cli(
        "query",
        "-c",
        "match (t:PhysicalTable) RETURN t.name AS table_name,"
        " t.comment AS comment ORDER BY t.name",
    )
    assert code == 0
    lines, m, rows = _parse_summary(out)
    assert m.group(2) == "2"
    assert json.loads(m.group(3)) == ["table_name", "comment"]
    assert rows == [
        {"table_name": "customers", "comment": "客户信息表"},
        {"table_name": "orders", "comment": "订单明细表"},
    ]
    assert all(line.isascii() for line in lines)
    file_text = Path(m.group(1)).read_text(encoding="utf-8")
    assert "客户信息表" in file_text  # 文件 UTF-8 保留中文原样


def test_q07_ladybug_cross_node_join(ladybug_db: Path, write_config, run_cli) -> None:
    """Q07: 跨节点关系查询（Table-HAS_COLUMN->Col）"""
    write_config(graph={"backend": "ladybug", "ladybug": {"db_path": str(ladybug_db)}})
    code, out, _err = run_cli(
        "query",
        "-c",
        "MATCH (t:PhysicalTable)-[:HAS_COLUMN]->(c:Col)"
        " WHERE t.name = 'orders'"
        " RETURN c.name AS col, c.order_no AS ord ORDER BY c.order_no",
    )
    assert code == 0
    _lines, m, rows = _parse_summary(out)
    assert json.loads(m.group(3)) == ["col", "ord"]
    assert rows == [
        {"col": "order_id", "ord": 1},
        {"col": "amount", "ord": 2},
        {"col": "status", "ord": 3},
    ]


def test_q08_ladybug_empty_result(ladybug_db: Path, write_config, run_cli) -> None:
    """Q08: 查询无匹配 → Data not found."""
    write_config(graph={"backend": "ladybug", "ladybug": {"db_path": str(ladybug_db)}})
    code, out, _err = run_cli(
        "query",
        "-c",
        "MATCH (t:PhysicalTable) WHERE t.name = 'not_exist' RETURN t.name AS name",
    )
    assert code == 0
    assert out.strip() == "Data not found."


def test_q09_ladybug_rejects_non_match(ladybug_db: Path, write_config, run_cli) -> None:
    """Q09: 非 MATCH 语句被拒绝"""
    write_config(graph={"backend": "ladybug", "ladybug": {"db_path": str(ladybug_db)}})
    code, out, _err = run_cli("query", "-c", "CREATE (n:PhysicalTable)")
    assert code == 1
    assert out.strip() == "Please write a MATCH query."


def test_q10_ladybug_invalid_cypher_concise_stderr(
    ladybug_db: Path, write_config, run_cli
) -> None:
    """Q10: 非法 Cypher → stderr ≤2 行可读原因 + 提示、stdout 空、退出码 1"""
    write_config(graph={"backend": "ladybug", "ladybug": {"db_path": str(ladybug_db)}})
    code, out, err = run_cli("query", "-c", "MATCH (n RETURN n")

    assert code == 1
    assert out == ""
    lines = err.strip().splitlines()
    assert len(lines) == 2
    assert lines[0].startswith("❌ 查询失败: Parser exception:")
    assert "offset: " in lines[0]
    assert lines[1].startswith("   提示: ")
    assert "GOVIO_DEBUG=1" in lines[1]
    assert "Traceback" not in err
    assert "Generated Cypher Statement is not valid" not in err


def test_q10a_ladybug_reserved_alias_hint(
    ladybug_db: Path, write_config, run_cli
) -> None:
    """Q10a: AS desc 撞保留字 → 原因含 offset、提示建议改别名/反引号，全程无栈帧"""
    write_config(graph={"backend": "ladybug", "ladybug": {"db_path": str(ladybug_db)}})
    code, out, err = run_cli(
        "query", "-c", "MATCH (t:PhysicalTable) RETURN t.name AS desc"
    )

    assert code == 1
    assert out == ""
    lines = err.strip().splitlines()
    assert len(lines) == 2
    assert "mismatched input 'desc'" in lines[0]
    assert "offset: " in lines[0]
    # 100+ token 的期望列表被折叠，输出不刷屏
    assert "…}" in lines[0]
    assert len(lines[0]) < 300
    assert "保留字" in lines[1]
    assert "`desc`" in lines[1]
    assert "Traceback" not in err


def test_q10b_ladybug_missing_label_hint(
    ladybug_db: Path, write_config, run_cli
) -> None:
    """Q10b: 不存在的节点标签 → Binder 原因 + Ladybug 方言的查标签/边类型提示"""
    write_config(graph={"backend": "ladybug", "ladybug": {"db_path": str(ladybug_db)}})
    code, out, err = run_cli("query", "-c", "MATCH (x:NoSuchLabel) RETURN x LIMIT 300")

    assert code == 1
    assert out == ""
    lines = err.strip().splitlines()
    assert len(lines) == 2
    assert (
        lines[0] == "❌ 查询失败: Binder exception: Table NoSuchLabel does not exist."
    )
    # Ladybug 实测：label(n) / label(r) 可用，type(r) 报 Catalog exception
    assert "MATCH (n) RETURN DISTINCT label(n) AS label" in lines[1]
    assert "MATCH ()-[r]->() RETURN DISTINCT label(r) AS type" in lines[1]
    assert "type(r)" not in lines[1]


def test_q10c_ladybug_missing_edge_type_hint(
    ladybug_db: Path, write_config, run_cli
) -> None:
    """Q10c: 不存在的边类型 → Binder 原因 + 查可用边类型的提示（stderr 2 行）"""
    write_config(graph={"backend": "ladybug", "ladybug": {"db_path": str(ladybug_db)}})
    code, out, err = run_cli(
        "query", "-c", "MATCH ()-[r:NO_SUCH_EDGE]->() RETURN r LIMIT 300"
    )

    assert code == 1
    assert out == ""
    lines = err.strip().splitlines()
    assert len(lines) == 2
    assert lines[0].startswith("❌ 查询失败: Binder exception: Table NO_SUCH_EDGE")
    assert "label(r)" in lines[1]
    assert "Traceback" not in err


def test_q10e_ladybug_missing_property_hint(
    ladybug_db: Path, write_config, run_cli
) -> None:
    """Q10e: 不存在的属性 → Binder 原因 + 属性名拼写/属性清单提示（stderr 2 行）"""
    write_config(graph={"backend": "ladybug", "ladybug": {"db_path": str(ladybug_db)}})
    code, out, err = run_cli(
        "query", "-c", "MATCH (t:PhysicalTable) RETURN t.no_such_prop LIMIT 300"
    )

    assert code == 1
    assert out == ""
    lines = err.strip().splitlines()
    assert len(lines) == 2
    assert lines[0] == (
        "❌ 查询失败: Binder exception: Cannot find property no_such_prop for t."
    )
    assert "属性名可能拼错" in lines[1]
    assert "RETURN * LIMIT 1" in lines[1]
    assert "Traceback" not in err


def test_q10d_ladybug_invalid_cypher_debug_keeps_traceback(
    ladybug_db: Path, write_config, run_cli, monkeypatch
) -> None:
    """Q10d: GOVIO_DEBUG=1 时额外回显完整栈帧与原始错误，退出码仍为 1"""
    write_config(graph={"backend": "ladybug", "ladybug": {"db_path": str(ladybug_db)}})
    monkeypatch.setenv("GOVIO_DEBUG", "1")
    code, out, err = run_cli("query", "-c", "MATCH (x:NoSuchLabel) RETURN x")

    assert code == 1
    assert out == ""
    assert "Traceback (most recent call last)" in err
    assert "Generated Cypher Statement is not valid" in err
    assert err.count("❌ 查询失败: ") == 1


def test_q11_ladybug_missing_db_path(write_config, run_cli) -> None:
    """Q11: 配置缺 ladybug.db_path → 报错退出 1"""
    write_config(graph={"backend": "ladybug", "ladybug": {}})
    code, out, _err = run_cli("query", "-c", "MATCH (n) RETURN n")
    assert code == 1
    assert "配置文件缺少 graph.ladybug.db_path 字段" in out


# ---------------------------------------------------------------------------
# 配置校验
# ---------------------------------------------------------------------------


def test_q12_missing_config(run_cli) -> None:
    """Q12: 配置文件不存在 → 提示先 onboard，退出 1"""
    code, out, _err = run_cli("query", "-c", "MATCH (n) RETURN n")
    assert code == 1
    assert "配置文件不存在，请先运行 govio-cli onboard" in out


def test_q13_missing_backend_field(write_config, run_cli) -> None:
    """Q13: graph.backend 缺失 → 报错退出 1"""
    write_config(graph={})
    code, out, _err = run_cli("query", "-c", "MATCH (n) RETURN n")
    assert code == 1
    assert "配置文件缺少 'graph.backend' 字段" in out


def test_q14_unsupported_backend(write_config, run_cli) -> None:
    """Q14: 未知 backend → 报错退出 1"""
    write_config(graph={"backend": "neo4j"})
    code, out, _err = run_cli("query", "-c", "MATCH (n) RETURN n")
    assert code == 1
    assert "不支持的 backend: neo4j" in out
