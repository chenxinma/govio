"""observe profile 画像证据测试（docs/tasks/N2-explore-profiling/FRD.md §6）

覆盖：候选键（单列/复合/NULL 破坏/键超集剔除）、精确 FD（违例组/支持度/
含 NULL 决定子/常量列/键超集/非最小决定子）、NULL 率/cardinality/
enum_values/类型与长度推断、FK 扇出、行数上限截断（含环境变量）、
MAX_GROUPS 截断、输出 JSON 契约与失败退出码、evidence token 格式。
"""

import json
import logging
import re
from decimal import Decimal

import pandas as pd
import pytest

from govio.cli import observe as observe_mod
from govio.observe_data.core import profiler as profiler_mod
from govio.observe_data.core.observe_store import ObserveStore
from govio.observe_data.core.profiler import (
    DEFAULT_MAX_ROWS,
    MAX_ROWS_ENV_VAR,
    DataFrameProfiler,
    resolve_max_rows,
)


def _profile(df: pd.DataFrame, **kwargs) -> dict:
    return DataFrameProfiler(**kwargs).profile(df)


def _key_columns(result: dict) -> list[tuple[str, ...]]:
    return [tuple(k["columns"]) for k in result["candidate_keys"]]


def _fd_pairs(result: dict) -> set[tuple[tuple[str, ...], str]]:
    return {
        (tuple(fd["determinant"]), fd["dependent"])
        for fd in result["functional_dependencies"]
    }


def _column(result: dict, name: str) -> dict:
    return next(c for c in result["columns"] if c["name"] == name)


# ---------------------------------------------------------------------------
# 候选键证据
# ---------------------------------------------------------------------------


class TestCandidateKeys:
    def test_single_column_unique_reported(self):
        """单列唯一且非空 → 候选键证据 explore:unique"""
        df = pd.DataFrame({"id": [1, 2, 3], "city": ["x", "x", "y"]})
        result = _profile(df)

        assert _key_columns(result) == [("id",)]
        key = result["candidate_keys"][0]
        assert key["evidence"] == "explore:unique"
        assert key["confidence"] == 1.0
        assert key["truncated"] is False

    def test_composite_key_when_singles_not_unique(self):
        """单列均不唯一但列组唯一 → 复合候选键"""
        df = pd.DataFrame({"a": [1, 1, 2, 2], "b": [1, 2, 1, 2]})
        result = _profile(df)

        assert _key_columns(result) == [("a", "b")]

    def test_null_breaks_uniqueness(self):
        """含 NULL 的列 / 列组不是候选键（唯一也不报）"""
        df = pd.DataFrame({"id": [1, 2, None], "grp": ["a", "a", "a"]})
        result = _profile(df)
        assert _key_columns(result) == []

        df_pair = pd.DataFrame({"a": [1, 1, 2, 2], "b": [1, 2, None, 2]})
        result_pair = _profile(df_pair)
        assert _key_columns(result_pair) == []

    def test_key_superset_not_reported(self):
        """含更小键的列组是键超集，不报候选键"""
        df = pd.DataFrame({"id": [1, 2, 3], "city": ["x", "x", "y"]})
        result = _profile(df)

        assert ("id", "city") not in _key_columns(result)

    def test_empty_dataframe_no_inference_evidence(self):
        """0 行扫描不产出推断类证据"""
        result = _profile(pd.DataFrame({"id": pd.Series([], dtype=int)}))

        assert result["row_count"] == 0
        assert result["scanned_rows"] == 0
        assert result["candidate_keys"] == []
        assert result["functional_dependencies"] == []
        assert result["fk_fanout"] == []


# ---------------------------------------------------------------------------
# 精确 FD 证据
# ---------------------------------------------------------------------------


class TestFunctionalDependencies:
    def test_fd_reported_when_no_violations(self):
        """无违例组的依赖才报：字段与 token 齐全"""
        df = pd.DataFrame(
            {
                "zip": ["1", "1", "2", "2", "3", "3"],
                "city": ["A", "A", "B", "B", "C", "C"],
            }
        )
        result = _profile(df)

        assert (("zip",), "city") in _fd_pairs(result)
        fd = next(
            f for f in result["functional_dependencies"] if f["dependent"] == "city"
        )
        assert fd["determinant"] == ["zip"]
        assert fd["violating_groups"] == 0
        assert fd["determinant_groups"] == 3
        assert fd["evidence"] == "explore:fd=zip->city"
        assert fd["confidence"] == 1.0
        assert fd["truncated"] is False

    def test_fd_not_reported_with_violations(self):
        """有违例组的依赖不报"""
        df = pd.DataFrame(
            {
                "zip": ["1", "1", "2", "2"],
                "city": ["A", "B", "B", "C"],
            }
        )
        result = _profile(df)

        assert (("zip",), "city") not in _fd_pairs(result)

    def test_fd_not_reported_without_support(self):
        """支持度不足（近唯一决定子）不报；提高 --max-group-ratio 后报"""
        zip_col = [1, 2, 3, 4, 5, 6, 7, 8, 1, 2]
        df = pd.DataFrame({"zip": zip_col, "city": [f"c{z}" for z in zip_col]})
        result = _profile(df)

        assert (("zip",), "city") not in _fd_pairs(result)

        result_loose = _profile(df, max_group_ratio=0.9)
        assert (("zip",), "city") in _fd_pairs(result_loose)

    def test_fd_null_determinant_not_reported(self):
        """含 NULL 的决定子不报"""
        df = pd.DataFrame(
            {
                "zip": ["1", "1", "2", "2", None],
                "city": ["A", "A", "B", "B", "E"],
            }
        )
        result = _profile(df)

        assert (("zip",), "city") not in _fd_pairs(result)

    def test_fd_constant_columns_not_reported(self):
        """常量列两边都不参与 FD（决定子常量不报、被决定常量不报）"""
        df = pd.DataFrame(
            {
                "zip": ["1", "1", "2", "2", "3", "3"],
                "city": ["A", "A", "B", "B", "C", "C"],
                "const_col": ["K"] * 6,
            }
        )
        result = _profile(df)

        assert all("const_col" not in det for det, _ in _fd_pairs(result))
        assert all(dep != "const_col" for _, dep in _fd_pairs(result))

    def test_fd_key_and_key_superset_not_reported(self):
        """键与键超集作决定子不报（决定一切的伪 FD）"""
        df = pd.DataFrame(
            {
                "id": [1, 2, 3, 4],
                "city": ["A", "B", "C", "D"],
                "tag": ["t", "t", "u", "u"],
            }
        )
        result = _profile(df)

        assert (("id",), "city") not in _fd_pairs(result)
        assert (("id", "tag"), "city") not in _fd_pairs(result)

    def test_fd_non_minimal_determinant_not_reported(self):
        """真子集已决定该列 → 非最小决定子不报"""
        df = pd.DataFrame(
            {
                "zip": ["1", "1", "2", "2", "3", "3"],
                "city": ["A", "A", "B", "B", "C", "C"],
                "state": ["S1", "S1", "S2", "S2", "S3", "S3"],
            }
        )
        result = _profile(df)

        assert (("zip",), "city") in _fd_pairs(result)
        assert (("zip", "state"), "city") not in _fd_pairs(result)

    def test_fd_composite_determinant_token(self):
        """复合决定子精确成立才报，token 形如 explore:fd=a,b->c"""
        df = pd.DataFrame(
            {
                "a": [1, 1, 2, 2, 1, 1, 2, 2],
                "b": [1, 2, 1, 2, 1, 2, 1, 2],
                "c": ["x", "y", "y", "x", "x", "y", "y", "x"],
            }
        )
        result = _profile(df)

        assert (("a", "b"), "c") in _fd_pairs(result)
        fd = next(
            f
            for f in result["functional_dependencies"]
            if f["determinant"] == ["a", "b"]
        )
        assert fd["evidence"] == "explore:fd=a,b->c"
        assert fd["determinant_groups"] == 4
        assert (("a",), "c") not in _fd_pairs(result)
        assert (("b",), "c") not in _fd_pairs(result)

    def test_fd_max_groups_truncates(self):
        """决定子组数超 MAX_GROUPS 置 truncated + confidence 0.5"""
        df = pd.DataFrame(
            {
                "zip": ["1", "1", "2", "2", "3", "3"],
                "city": ["A", "A", "B", "B", "C", "C"],
            }
        )
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(profiler_mod, "MAX_GROUPS", 2)
            result = _profile(df)

        fd = next(
            f for f in result["functional_dependencies"] if f["dependent"] == "city"
        )
        assert fd["truncated"] is True
        assert fd["confidence"] == 0.5
        assert fd["determinant_groups"] == 2


# ---------------------------------------------------------------------------
# 列级证据：NULL 率 / distinct / 枚举值 / 类型与长度
# ---------------------------------------------------------------------------


class TestColumnEvidence:
    def test_null_rate_and_cardinality(self):
        df = pd.DataFrame({"tag": ["A", "B", "B", None, None, "C", "C", "C", "C", "C"]})
        col = _column(_profile(df), "tag")

        assert col["nullable"] is True
        assert col["null_count"] == 2
        assert col["null_rate"] == 0.2
        assert col["cardinality"] == 3
        assert col["cardinality_ratio"] == 0.3
        assert "explore:null_rate=0.2" in col["evidence"]
        assert "explore:cardinality=3" in col["evidence"]

    def test_null_rate_zero_token(self):
        """token 形如 explore:null_rate=0.0（FRD §4 样例）"""
        df = pd.DataFrame({"id": [1, 2]})
        col = _column(_profile(df), "id")

        assert col["null_rate"] == 0.0
        assert "explore:null_rate=0.0" in col["evidence"]

    def test_enum_values_small_cardinality(self):
        """小基数列输出 enum_values + 占比（count 降序、NULL 不入枚举）"""
        df = pd.DataFrame({"tag": ["A", "B", "B", "C", None] * 2})
        col = _column(_profile(df), "tag")

        assert [e["value"] for e in col["enum_values"]] == ["B", "A", "C"]
        assert col["enum_values"][0] == {"value": "B", "count": 4, "ratio": 0.4}
        assert col["enum_values"][1] == {"value": "A", "count": 2, "ratio": 0.2}

    def test_enum_values_null_for_high_cardinality(self):
        values = [f"v{i}" for i in range(30)]
        col = _column(_profile(pd.DataFrame({"tag": values})), "tag")

        assert col["enum_values"] is None

    def test_type_inference_integer(self):
        col = _column(_profile(pd.DataFrame({"id": [100, 200, 300]})), "id")

        assert col["dtype"] == "integer"
        assert col["inferred_type"] == "integer"
        assert col["precision_scale"] == {"precision": 3, "scale": 0}
        assert col["string_length"] is None

    def test_type_inference_string_length(self):
        df = pd.DataFrame({"code": ["ab", "cde", "f"]})
        col = _column(_profile(df), "code")

        assert col["dtype"] == "string"
        assert col["inferred_type"] == "varchar(3)"
        assert col["string_length"] == {"min": 1, "max": 3}
        assert col["precision_scale"] is None

    def test_type_inference_float_precision_scale(self):
        df = pd.DataFrame({"price": [1.5, 2.25]})
        col = _column(_profile(df), "price")

        assert col["dtype"] == "float"
        assert col["inferred_type"] == "double"
        assert col["precision_scale"] == {"precision": 3, "scale": 2}

    def test_type_inference_decimal(self):
        df = pd.DataFrame({"amount": [Decimal("1.50"), Decimal("2.25")]})
        col = _column(_profile(df), "amount")

        assert col["dtype"] == "decimal"
        assert col["inferred_type"] == "numeric(3,2)"

    def test_type_inference_boolean_and_datetime(self):
        df = pd.DataFrame(
            {
                "flag": [True, False, True],
                "ts": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
            }
        )
        result = _profile(df)

        flag = _column(result, "flag")
        assert flag["dtype"] == "boolean"
        assert flag["inferred_type"] == "boolean"

        ts = _column(result, "ts")
        assert ts["dtype"] == "datetime"
        assert ts["inferred_type"] == "timestamp"


# ---------------------------------------------------------------------------
# FK 扇出证据
# ---------------------------------------------------------------------------


class TestFkFanout:
    def test_fanout_for_fk_candidate_columns(self):
        """严格命名口径 FK 候选列（_id 后缀 / 整名列 id）出扇出证据"""
        df = pd.DataFrame(
            {
                "id": [1, 2, 3, 4, 5, 6],
                "order_id": [1, 1, 1, 2, 2, 3],
                "city": ["A", "A", "B", "B", "C", "C"],
            }
        )
        result = _profile(df)
        fanout = {f["column"]: f for f in result["fk_fanout"]}

        assert set(fanout) == {"id", "order_id"}
        order = fanout["order_id"]
        assert order["distinct_group_count"] == 3
        assert order["max_group_size"] == 3
        assert order["max_group_ratio"] == 0.5
        assert order["evidence"] == "explore:fanout=order_id"
        assert order["confidence"] == 1.0
        assert order["truncated"] is False

    def test_fanout_ignores_null_values(self):
        """扇出按非 NULL 值分组"""
        df = pd.DataFrame({"order_id": [1, 1, None, 2, None]})
        result = _profile(df)
        fanout = {f["column"]: f for f in result["fk_fanout"]}

        assert fanout["order_id"]["distinct_group_count"] == 2
        assert fanout["order_id"]["max_group_size"] == 2


# ---------------------------------------------------------------------------
# 行数上限与截断
# ---------------------------------------------------------------------------


class TestRowLimit:
    def test_default_max_rows_truncates(self):
        """默认 1000 行上限：截断置 truncated + confidence 0.5，如实标注行数"""
        df = pd.DataFrame({"id": list(range(1500))})
        result = _profile(df)

        assert result["row_count"] == 1500
        assert result["scanned_rows"] == 1000
        assert result["truncated"] is True
        key = result["candidate_keys"][0]
        assert key["truncated"] is True
        assert key["confidence"] == 0.5
        col = _column(result, "id")
        assert col["confidence"] == 0.5
        assert col["cardinality"] == 1000

    def test_no_truncation_below_limit(self):
        df = pd.DataFrame({"id": [1, 2, 3]})
        result = _profile(df)

        assert result["truncated"] is False
        assert result["scanned_rows"] == 3

    def test_env_var_changes_limit(self):
        """环境变量 GOVIO_OBSERVE_PROFILE_MAX_ROWS 改上限生效"""
        df = pd.DataFrame({"id": list(range(10))})
        with pytest.MonkeyPatch.context() as mp:
            mp.setenv(MAX_ROWS_ENV_VAR, "4")
            result = _profile(df, max_rows=resolve_max_rows())

        assert result["scanned_rows"] == 4
        assert result["row_count"] == 10
        assert result["truncated"] is True

    @pytest.mark.parametrize("bad_value", ["abc", "0", "-5", "2.5"])
    def test_env_var_invalid_falls_back(self, bad_value, caplog):
        """非法值回落默认 1000 并 logging 告警"""
        with pytest.MonkeyPatch.context() as mp:
            mp.setenv(MAX_ROWS_ENV_VAR, bad_value)
            with caplog.at_level(logging.WARNING, logger=profiler_mod.__name__):
                value = resolve_max_rows()

        assert value == DEFAULT_MAX_ROWS
        assert MAX_ROWS_ENV_VAR in caplog.text

    def test_env_var_unset_uses_default(self):
        with pytest.MonkeyPatch.context() as mp:
            mp.delenv(MAX_ROWS_ENV_VAR, raising=False)
            assert resolve_max_rows() == DEFAULT_MAX_ROWS


# ---------------------------------------------------------------------------
# 组合证据上限
# ---------------------------------------------------------------------------


class TestPairEvidenceLimit:
    def test_over_50_columns_skips_pair_evidence(self):
        """列数超 MAX_COLUMNS_FOR_PAIRS：不出组合证据并标注"""
        data = {f"c{i}": [i, i, i + 1, i + 1] for i in range(51)}
        data["c0"] = [1, 2, 3, 4]
        result = _profile(pd.DataFrame(data))

        assert result["pair_evidence_skipped"] is True
        assert all(len(k["columns"]) == 1 for k in result["candidate_keys"])
        assert all(
            len(fd["determinant"]) == 1 for fd in result["functional_dependencies"]
        )

    def test_within_limit_reports_pairs(self):
        df = pd.DataFrame({"a": [1, 1, 2, 2], "b": [1, 2, 1, 2]})
        result = _profile(df)

        assert result["pair_evidence_skipped"] is False
        assert ("a", "b") in _key_columns(result)


# ---------------------------------------------------------------------------
# 输出 JSON 契约与失败退出码（I1/J2 契约）
# ---------------------------------------------------------------------------


class TestOutputContract:
    def _store_df(self, monkeypatch, tmp_path) -> None:
        monkeypatch.chdir(tmp_path)
        store = ObserveStore()
        store.store(
            "t1",
            pd.DataFrame({"id": [1, 2], "city": ["A", "B"]}),
            "ds1",
            "SELECT 1",
        )

    def test_cmd_profile_success_json(self, monkeypatch, tmp_path, capsys):
        self._store_df(monkeypatch, tmp_path)

        observe_mod.cmd_profile({}, None, None)

        payload = json.loads(capsys.readouterr().out)
        assert payload["success"] is True
        assert set(payload) == {"success", "tables"}
        table = payload["tables"]["t1"]
        assert set(table) == {
            "row_count",
            "scanned_rows",
            "truncated",
            "pair_evidence_skipped",
            "columns",
            "candidate_keys",
            "functional_dependencies",
            "fk_fanout",
        }
        assert table["row_count"] == 2

    def test_cmd_profile_missing_dataframe_exits_one(
        self, monkeypatch, tmp_path, capsys
    ):
        self._store_df(monkeypatch, tmp_path)

        with pytest.raises(SystemExit) as exc:
            observe_mod.cmd_profile({}, ["missing_df"], None)

        assert exc.value.code == 1
        captured = capsys.readouterr()
        payload = json.loads(captured.out)
        assert payload == {
            "success": False,
            "error": "DataFrame 'missing_df' 不存在",
        }
        assert "❌" in captured.err
        assert "❌" not in captured.out

    def test_cmd_profile_bad_max_group_ratio_exits_one(
        self, monkeypatch, tmp_path, capsys
    ):
        self._store_df(monkeypatch, tmp_path)

        for bad in (0.0, -0.5, 1.5):
            with pytest.raises(SystemExit) as exc:
                observe_mod.cmd_profile({}, ["t1"], bad)
            assert exc.value.code == 1
            captured = capsys.readouterr()
            assert json.loads(captured.out)["success"] is False
            assert "❌" in captured.err

    def test_cmd_profile_env_truncation(self, monkeypatch, tmp_path, capsys):
        monkeypatch.chdir(tmp_path)
        store = ObserveStore()
        store.store(
            "big",
            pd.DataFrame({"id": list(range(10))}),
            "ds1",
            "SELECT 1",
        )

        monkeypatch.setenv(MAX_ROWS_ENV_VAR, "4")
        observe_mod.cmd_profile({}, None, None)

        payload = json.loads(capsys.readouterr().out)
        table = payload["tables"]["big"]
        assert table["row_count"] == 10
        assert table["scanned_rows"] == 4
        assert table["truncated"] is True


# ---------------------------------------------------------------------------
# evidence token 格式
# ---------------------------------------------------------------------------


class TestEvidenceTokens:
    def test_token_formats(self):
        df = pd.DataFrame(
            {
                "id": [1, 2, 3, 4, 5, 6],
                "order_id": [1, 1, 1, 2, 2, 3],
                "zip": ["1", "1", "2", "2", "3", "3"],
                "city": ["A", "A", "B", "B", "C", "C"],
            }
        )
        result = _profile(df)

        assert _fd_pairs(result) == {(("zip",), "city"), (("city",), "zip")}

        for col in result["columns"]:
            assert re.fullmatch(r"explore:null_rate=\d+(\.\d+)?", col["evidence"][0]), (
                col["evidence"]
            )
            assert re.fullmatch(r"explore:cardinality=\d+", col["evidence"][1]), col[
                "evidence"
            ]
        for key in result["candidate_keys"]:
            assert key["evidence"] == "explore:unique"
        for fd in result["functional_dependencies"]:
            assert re.fullmatch(
                r"explore:fd=[\w\-]+(,[\w\-]+)*->[\w\-]+", fd["evidence"]
            ), fd["evidence"]
        for fanout in result["fk_fanout"]:
            assert re.fullmatch(r"explore:fanout=[\w\-]+", fanout["evidence"]), fanout[
                "evidence"
            ]
