"""skills↔CLI 输出形状契约测试（golden 基准见 tests/golden/）。

锁定 4 个 Agent API 的输出形状（FRD docs/tasks/A1-architecture-guardrails/FRD.md §4）：
- `sql build`：SQL 文本逐字节 golden + 退出码 + 错误双路（stderr 前缀契约）
- `sql caliber`：stdout 单行 JSON 形状（jsonschema + loads→dumps 往返逐字节）
- `observe` 系列：`{"success": bool, "error"?}` 信封族（indent=2 JSON）
- `query`：摘要行正则 golden + JSONL 文件记录形状 + 内联阈值 + 错误双路

纪律：只锁形状（字段名/类型/枚举/摘要行格式/退出码/stdout·stderr 双路），
不锁数据值与 A2 将删除的 networkx 行为；query 面打桩 Ladybug 图接口、
caliber 面打桩图读取、observe 面用真实 DuckDB（纯 pip 依赖），全部离线可跑。
"""

import json
import re
import sys
from pathlib import Path
from typing import Any

import duckdb
import jsonschema
import pytest

from govio.cli import query as query_mod
from govio.cli import sql as sql_mod
from govio.cli.main import main
from govio.metadata.caliber import CaliberMetric, MetricColumn

GOLDEN_DIR = Path(__file__).parent / "golden"


# ---------------------------------------------------------------------------
# 夹具与工具
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """隔离 HOME 与 cwd（配置、.govio 输出、ObserveStore 均落临时目录）"""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture
def run_cli(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture):
    """以 govio-cli 真实入口执行命令，返回 (exit_code, stdout, stderr)"""

    def _run(*argv: str) -> tuple[int, str, str]:
        capsys.readouterr()
        monkeypatch.setattr(sys, "argv", ["govio-cli", *argv])
        code = 0
        try:
            main()
        except SystemExit as e:
            code = e.code if isinstance(e.code, int) else 1
        captured = capsys.readouterr()
        return code, captured.out, captured.err

    return _run


class StubConfigManager:
    """ConfigManager 打桩：返回固定配置，不读磁盘"""

    def __init__(self, config: dict | None):
        self._config = config

    def exists(self) -> bool:
        return self._config is not None

    def load(self) -> dict:
        return self._config or {}


def _golden_text(name: str) -> str:
    return (GOLDEN_DIR / name).read_text(encoding="utf-8")


def _golden_schema(name: str) -> dict[str, Any]:
    return json.loads(_golden_text(name))


def _validate(instance: Any, schema_name: str) -> None:
    jsonschema.validate(instance=instance, schema=_golden_schema(schema_name))


# ---------------------------------------------------------------------------
# 1. sql build：SQL 文本逐字节 + 退出码 + 错误双路
# ---------------------------------------------------------------------------

BUILD_INPUT = GOLDEN_DIR / "inputs" / "query_build_basic.json"
SQL_GOLDEN = GOLDEN_DIR / "sql_build_basic.sql"


def _lf(data: bytes) -> bytes:
    """换行归一：git autocrlf 会让 Windows 工作区文本为 CRLF，逐字节比较以 LF 为基准"""
    return data.replace(b"\r\n", b"\n")


def test_sql_build_stdout_sql_text_matches_golden_bytes(run_cli):
    """sql build 不带 -o：stdout 的 SQL 文本与 golden 逐字节一致，退出码 0"""
    code, out, err = run_cli("sql", "build", "-f", str(BUILD_INPUT))
    assert code == 0
    assert _lf(out.encode("utf-8")) == _lf(SQL_GOLDEN.read_bytes())
    assert err == ""


def test_sql_build_output_file_matches_golden_bytes(run_cli, tmp_path):
    """sql build 带 -o：stdout 为空，文件内容与 golden 一致（逐字节；换行符按平台归一）"""
    target = tmp_path / "out.sql"
    code, out, err = run_cli("sql", "build", "-f", str(BUILD_INPUT), "-o", str(target))
    assert code == 0
    assert out == ""
    assert err == ""
    assert target.read_bytes().replace(b"\r\n", b"\n") == _lf(SQL_GOLDEN.read_bytes())


def test_sql_build_missing_file_error_contract(run_cli):
    code, out, err = run_cli("sql", "build", "-f", "no_such.json")
    assert code == 1
    assert out == ""
    assert err.startswith("错误：文件不存在：")


def test_sql_build_invalid_json_error_contract(run_cli, tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{ not json", encoding="utf-8")
    code, out, err = run_cli("sql", "build", "-f", str(bad))
    assert code == 1
    assert out == ""
    assert err.startswith("错误：JSON 解析失败：")


def test_sql_build_assembly_failure_error_contract(run_cli, tmp_path):
    empty = tmp_path / "empty.json"
    empty.write_text('{"metrics": []}', encoding="utf-8")
    code, out, err = run_cli("sql", "build", "-f", str(empty))
    assert code == 1
    assert out == ""
    assert err.startswith("错误：SQL 组装失败：")


# ---------------------------------------------------------------------------
# 2. sql caliber：stdout 单行 JSON 形状
# ---------------------------------------------------------------------------


class StubGraph:
    pass


KNOWN_METRIC = CaliberMetric(
    id="ME00000001",
    code="m_sales",
    name="销售额",
    formula="SUM(amount)",
    columns=[MetricColumn("amount", "measure")],
)


def _setup_caliber_stubs(monkeypatch: pytest.MonkeyPatch) -> None:
    """打桩：配置 + 图工厂 + 图读取（同 tests/test_caliber_cli.py 既有做法）"""
    monkeypatch.setattr(
        sql_mod,
        "ConfigManager",
        lambda: StubConfigManager({"graph": {"backend": "networkx"}}),
    )
    monkeypatch.setattr(
        "govio.core.graph_factory.GraphFactory.create",
        staticmethod(lambda cfg: StubGraph()),
    )
    monkeypatch.setattr(
        "govio.metadata.caliber.read_metric_caliber",
        lambda graph, ref: KNOWN_METRIC if ref == "m_sales" else None,
    )


def test_sql_caliber_single_line_json_matches_golden_shape(
    monkeypatch: pytest.MonkeyPatch, run_cli
):
    """caliber 比对完成：stdout 单行 JSON，loads→dumps 往返逐字节，形状过 golden schema"""
    _setup_caliber_stubs(monkeypatch)
    code, out, err = run_cli(
        "sql",
        "caliber",
        "--sql",
        "SELECT AVG(price) FROM orders",
        "--metric",
        "m_sales",
    )
    assert code == 0
    assert err == ""
    lines = out.strip().splitlines()
    assert len(lines) == 1
    line = lines[0]
    payload = json.loads(line)
    # 序列化契约：json.dumps 默认分隔符 + ensure_ascii，往返逐字节一致
    assert json.dumps(payload, ensure_ascii=True) == line
    _validate(payload, "sql_caliber_results.schema.json")
    assert list(payload.keys()) == ["results"]
    entry = payload["results"][0]
    assert list(entry.keys()) == ["metric", "status", "differences"]


def test_sql_caliber_unknown_metric_degrades_to_unknown(
    monkeypatch: pytest.MonkeyPatch, run_cli
):
    _setup_caliber_stubs(monkeypatch)
    code, out, _ = run_cli(
        "sql", "caliber", "--sql", "SELECT 1", "--metric", "no_such_metric"
    )
    assert code == 0
    payload = json.loads(out.strip())
    _validate(payload, "sql_caliber_results.schema.json")
    assert payload["results"][0]["status"] == "unknown"


def test_sql_caliber_missing_metric_error_contract(
    monkeypatch: pytest.MonkeyPatch, run_cli
):
    _setup_caliber_stubs(monkeypatch)
    code, out, err = run_cli("sql", "caliber", "--sql", "SELECT 1")
    assert code == 1
    assert out == ""
    assert err.startswith("错误：请至少指定一个 --metric")


def test_sql_caliber_missing_sql_error_contract(run_cli):
    code, out, err = run_cli("sql", "caliber", "--metric", "m_sales")
    assert code == 1
    assert out == ""
    assert err.startswith("错误：缺少 SQL 语句")


def test_sql_caliber_missing_sql_file_error_contract(run_cli):
    code, out, err = run_cli(
        "sql", "caliber", "--sql-file", "no_such.sql", "--metric", "m_sales"
    )
    assert code == 1
    assert out == ""
    assert err.startswith("错误：文件不存在：")


# ---------------------------------------------------------------------------
# 3. observe 系列：{"success": bool, "error"?} 信封族（真实 DuckDB）
# ---------------------------------------------------------------------------


@pytest.fixture
def duckdb_datasources(isolated_env: Path) -> dict[str, Any]:
    """两行样例表的 DuckDB 数据源（纯 pip 依赖，离线可跑）"""
    db_path = isolated_env / "sample.duckdb"
    conn = duckdb.connect(str(db_path))
    conn.execute(
        "CREATE TABLE orders AS SELECT * FROM (VALUES ('华东区', 100), ('华南区', 200))"
        " AS t(sales_unit, amount)"
    )
    conn.close()
    return {"local": {"url": f"duckdb://{db_path.as_posix()}", "connect_args": {}}}


@pytest.fixture
def observe_env(monkeypatch: pytest.MonkeyPatch, duckdb_datasources: dict):
    """observe 命令打桩配置（数据源指向临时 DuckDB）"""
    monkeypatch.setattr(
        "govio.cli.observe.ConfigManager",
        lambda: StubConfigManager({"datasources": duckdb_datasources}),
    )


def _load_orders(run_cli) -> dict[str, Any]:
    code, out, _ = run_cli(
        "observe",
        "load",
        "--name",
        "orders",
        "--datasource",
        "local",
        "--sql",
        "SELECT * FROM orders",
    )
    assert code == 0
    return json.loads(out)


def test_observe_load_envelope_matches_golden_shape(observe_env, run_cli):
    """load 成功：indent=2 JSON 信封 + load 变体字段名/类型"""
    code, out, err = run_cli(
        "observe",
        "load",
        "--name",
        "orders",
        "--datasource",
        "local",
        "--sql",
        "SELECT * FROM orders",
    )
    assert code == 0
    assert err == ""
    payload = json.loads(out)
    # 序列化契约：stdout 是 indent=2 的 JSON 对象
    assert out == json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    _validate(payload, "observe_envelope.schema.json")
    assert set(payload.keys()) == {"success", "name", "rows", "columns", "column_info"}
    assert payload["rows"] == 2
    assert payload["columns"] == 2


def test_observe_load_output_file_is_records_array(observe_env, run_cli, tmp_path):
    """load -o：返回加 output_file；文件是 JSON records 数组（键=列名、缩进 2）"""
    target = tmp_path / "orders.json"
    code, out, _ = run_cli(
        "observe",
        "load",
        "--name",
        "orders",
        "--datasource",
        "local",
        "--sql",
        "SELECT * FROM orders",
        "-o",
        str(target),
    )
    assert code == 0
    payload = json.loads(out)
    _validate(payload, "observe_envelope.schema.json")
    assert payload["output_file"] == str(target)
    records = json.loads(target.read_text(encoding="utf-8"))
    assert isinstance(records, list)
    assert all(list(r.keys()) == ["sales_unit", "amount"] for r in records)


def test_observe_load_memory_adds_source_tables(observe_env, run_cli):
    """load --memory：返回额外 source_tables 列表"""
    _load_orders(run_cli)
    code, out, _ = run_cli(
        "observe",
        "load",
        "--name",
        "total",
        "--memory",
        "--sql",
        "SELECT SUM(amount) AS total FROM orders",
    )
    assert code == 0
    payload = json.loads(out)
    _validate(payload, "observe_envelope.schema.json")
    assert payload["source_tables"] == ["orders"]


def test_observe_load_failure_envelope_and_stderr_route(observe_env, run_cli):
    """load 失败：stdout 仅 success/error 两键，stderr 另有 ❌ 行，退出码 1"""
    code, out, err = run_cli(
        "observe",
        "load",
        "--name",
        "bad",
        "--datasource",
        "local",
        "--sql",
        "SELECT * FROM no_such_table",
    )
    assert code == 1
    payload = json.loads(out)
    _validate(payload, "observe_envelope.schema.json")
    assert list(payload.keys()) == ["success", "error"]
    assert payload["error"]
    assert err.startswith("❌ ")


def test_observe_info_show_envelope_matches_golden_shape(observe_env, run_cli):
    """info --name（show）：success/name/rows/columns/schema[{column,dtype}]/sample"""
    _load_orders(run_cli)
    code, out, err = run_cli("observe", "info", "--name", "orders")
    assert code == 0
    assert err == ""
    payload = json.loads(out)
    assert out == json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    _validate(payload, "observe_envelope.schema.json")
    assert set(payload.keys()) == {
        "success",
        "name",
        "rows",
        "columns",
        "schema",
        "sample",
    }


def test_observe_missing_dataframe_failure_envelope(observe_env, run_cli):
    """DataFrame 不存在：失败信封（仅两键）+ stderr ❌ + 退出码 1"""
    code, out, err = run_cli("observe", "info", "--name", "no_such_df")
    assert code == 1
    payload = json.loads(out)
    _validate(payload, "observe_envelope.schema.json")
    assert list(payload.keys()) == ["success", "error"]
    assert err.startswith("❌ ")


def test_observe_release_shapes_match_golden(observe_env, run_cli):
    """release：单名 message 变体；--all 时 released[]+count 变体"""
    _load_orders(run_cli)
    code, out, _ = run_cli("observe", "release", "--name", "orders")
    assert code == 0
    payload = json.loads(out)
    _validate(payload, "observe_envelope.schema.json")
    assert list(payload.keys()) == ["success", "message"]

    _load_orders(run_cli)
    code, out, _ = run_cli("observe", "release", "--all")
    assert code == 0
    payload = json.loads(out)
    _validate(payload, "observe_envelope.schema.json")
    assert list(payload.keys()) == ["success", "released", "count"]
    assert payload["released"] == ["orders"]
    assert payload["count"] == 1


def test_observe_release_failure_envelope(observe_env, run_cli):
    code, out, err = run_cli("observe", "release", "--name", "no_such_df")
    assert code == 1
    payload = json.loads(out)
    _validate(payload, "observe_envelope.schema.json")
    assert list(payload.keys()) == ["success", "error"]
    assert err.startswith("❌ ")


def test_observe_chart_output_shape(observe_env, run_cli, tmp_path):
    """chart 成功：{success, output}，PNG 落盘"""
    _load_orders(run_cli)
    png = tmp_path / "chart.png"
    code, out, _ = run_cli(
        "observe",
        "chart",
        "--name",
        "orders",
        "--type",
        "bar",
        "--x",
        "sales_unit",
        "--y",
        "amount",
        "-o",
        str(png),
    )
    assert code == 0
    payload = json.loads(out)
    _validate(payload, "observe_envelope.schema.json")
    assert list(payload.keys()) == ["success", "output"]
    assert Path(payload["output"]).exists()


def test_observe_compare_shape(observe_env, run_cli):
    """compare 成功：success/schema/data 两个对象（载荷内部形状不锁）"""
    _load_orders(run_cli)
    code, out, _ = run_cli(
        "observe",
        "load",
        "--name",
        "orders2",
        "--datasource",
        "local",
        "--sql",
        "SELECT * FROM orders",
    )
    assert code == 0
    code, out, _ = run_cli(
        "observe",
        "compare",
        "--source",
        "orders",
        "--target",
        "orders2",
        "--join-columns",
        "sales_unit",
    )
    assert code == 0
    payload = json.loads(out)
    _validate(payload, "observe_envelope.schema.json")
    assert set(payload.keys()) == {"success", "schema", "data"}


# ---------------------------------------------------------------------------
# 4. query：摘要行正则 + JSONL 记录形状 + 内联阈值 + 错误双路
# ---------------------------------------------------------------------------


def _stub_ladybug(
    monkeypatch: pytest.MonkeyPatch, columns: list[str], data: list[list[Any]]
) -> None:
    """打桩 Ladybug 图接口：query_with_columns 返回固定列与行（形状与后端无关）"""

    class StubLadybugGraph:
        def __init__(self, db_path: str, read_only: bool = False):
            self.db_path = db_path

        def query_with_columns(self, cypher: str):
            return (columns, data)

    monkeypatch.setattr(
        "govio.cli.query.ConfigManager",
        lambda: StubConfigManager(
            {"graph": {"backend": "ladybug", "ladybug": {"db_path": "ontology.lbdb"}}}
        ),
    )
    monkeypatch.setattr(query_mod, "LadybugGraph", StubLadybugGraph)


def _summary_match(out: str) -> "re.Match[str]":
    pattern = _golden_text("query_summary_line.pattern").strip()
    lines = out.strip().splitlines()
    m = re.match(pattern, lines[0])
    assert m, f"摘要行不匹配 golden 正则: {lines[0] if lines else '<空输出>'}"
    return m


def test_query_summary_line_and_jsonl_match_golden(monkeypatch, run_cli):
    """query 成功（小结果）：摘要行过 golden 正则，JSONL 文件过记录 schema，stdout 全 ASCII"""
    _stub_ladybug(monkeypatch, ["system", "amount"], [["SSOP", 822], ["IHRO", 542]])
    code, out, err = run_cli("query", "-c", "MATCH (n) RETURN n")
    assert code == 0
    assert err == ""
    lines = out.strip().splitlines()
    m = _summary_match(out)
    rows = int(m.group("rows"))
    columns = json.loads(m.group("columns"))
    assert columns == ["system", "amount"]
    assert rows == 2
    records = [
        json.loads(line)
        for line in Path(m.group("path")).read_text(encoding="utf-8").splitlines()
    ]
    assert len(records) == rows
    record_schema = _golden_schema("query_result_record.schema.json")
    for record in records:
        jsonschema.validate(instance=record, schema=record_schema)
        assert set(record.keys()) == set(columns)
    # 行数 <= 内联阈值：摘要行后追加一行内联 JSON（= 文件全部记录）
    assert len(lines) == 2
    assert json.loads(lines[1]) == records
    assert all(line.isascii() for line in lines)


def test_query_large_result_file_only(monkeypatch, run_cli):
    """60 行结果：超内联阈值只有摘要行，文件保留全部行"""
    _stub_ladybug(monkeypatch, ["i", "name"], [[i, f"col_{i}"] for i in range(60)])
    code, out, _ = run_cli("query", "-c", "MATCH (n) RETURN n")
    assert code == 0
    lines = out.strip().splitlines()
    m = _summary_match(out)
    assert len(lines) == 1
    assert int(m.group("rows")) == 60
    file_rows = Path(m.group("path")).read_text(encoding="utf-8").splitlines()
    assert len(file_rows) == 60


def test_query_empty_result_data_not_found(monkeypatch, run_cli):
    """空结果：stdout 仅 Data not found.，不写结果文件，退出码 0"""
    _stub_ladybug(monkeypatch, ["system"], [])
    code, out, err = run_cli("query", "-c", "MATCH (n) RETURN n")
    assert code == 0
    assert out.strip() == "Data not found."
    assert err == ""
    assert not list(Path(".govio").glob("output-*.json"))


def test_query_missing_code_error_double_route(run_cli):
    """缺 -c：错误文案 stdout 原文 + stderr ❌ 行（双路），退出码 1"""
    message = "缺少查询语句，请用 -c/--code 指定查询语句"
    code, out, err = run_cli("query")
    assert code == 1
    assert out.strip() == message
    assert err.strip() == f"❌ {message}"


def test_query_non_match_error_double_route(monkeypatch, run_cli):
    """非 MATCH 语句：Please write a MATCH query. 双路输出，退出码 1"""
    _stub_ladybug(monkeypatch, ["system"], [["SSOP"]])
    message = "Please write a MATCH query."
    code, out, err = run_cli("query", "-c", "RETURN 1")
    assert code == 1
    assert out.strip() == message
    assert err.strip() == f"❌ {message}"
