"""DataFrame 画像：从扫描样本产出证据（不产出结论）

对 ObserveStore 中 DataFrame 的扫描样本产出证据 token 与置信度，供
govio-model 逆向流水线回填 evidence/confidence
（docs/tasks/N2-explore-profiling/FRD.md）。

纪律（FRD §2）：
- 给证据不给结论：只输出唯一性 / 精确 FD / NULL 率 / distinct / 扇出 /
  类型长度 / 量级证据，不输出「这是主键 / 这是外键」式判定；
- FD 精确推断：无违例组才报，不做名称相似度启发式；
- 本模块只读 DataFrame，不写任何数据源。

推断规模上限（照 Shape design/from_data 语义）：MAX_KEY_SIZE /
MAX_DETERMINANT / MAX_COLUMNS_FOR_PAIRS / MAX_GROUPS；FD 支持度阈值
MAX_GROUP_RATIO = 决定子 distinct 组数 / 扫描行数 ≤ 阈值（防近唯一列
伪造成「决定一切」的 FD），剔除含 NULL 决定子、常量列、键（超集）、
非最小决定子。MAX_GROUPS 超限的决定子不报任何 FD（宁缺勿假：截断
子集上的 0 违例不能作全量证据）；非最小决定子判定一律按全量扫描
重算真子集。evidence token 仅保证 [A-Za-z0-9_-] 列名可解析，结构化
字段（determinant/dependent/columns/name）为权威。
"""

from __future__ import annotations

import contextlib
import logging
import math
import os
from decimal import Decimal
from itertools import combinations
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

# 推断规模上限（照 Shape design/from_data）
MAX_KEY_SIZE = 2
MAX_DETERMINANT = 2
MAX_COLUMNS_FOR_PAIRS = 50
MAX_GROUPS = 100_000
MAX_GROUP_RATIO = 0.5
MAX_ENUM_VALUES = 20

# 画像扫描行数上限（GOVIO_OBSERVE_PROFILE_MAX_ROWS，默认 1000）
MAX_ROWS_ENV_VAR = "GOVIO_OBSERVE_PROFILE_MAX_ROWS"
DEFAULT_MAX_ROWS = 1000

# 值推断逻辑类（dtype 字段取值）与 pandas.api.types.infer_dtype 词汇映射
_INFER_DTYPE_TO_LOGICAL = {
    "integer": "integer",
    "mixed-integer": "mixed",
    "mixed-integer-float": "float",
    "floating": "float",
    "decimal": "decimal",
    "string": "string",
    "bytes": "string",
    "boolean": "boolean",
    "datetime64": "datetime",
    "datetime": "datetime",
    "date": "date",
    "time": "mixed",
    "timedelta64": "mixed",
    "timedelta": "mixed",
    "complex": "mixed",
    "categorical": "mixed",
    "mixed": "mixed",
    "empty": "empty",
}


def resolve_max_rows() -> int:
    """解析画像扫描行数上限（环境变量 GOVIO_OBSERVE_PROFILE_MAX_ROWS）

    Returns:
        int: 行数上限；未设置取默认 1000，非法值（非整数 / 非正数）回落
            默认并 logging 告警
    """
    raw = os.environ.get(MAX_ROWS_ENV_VAR)
    if raw is None:
        return DEFAULT_MAX_ROWS
    try:
        value = int(raw.strip())
    except ValueError:
        logger.warning(
            "%s 非法值 %r，回落默认 %d", MAX_ROWS_ENV_VAR, raw, DEFAULT_MAX_ROWS
        )
        return DEFAULT_MAX_ROWS
    if value <= 0:
        logger.warning(
            "%s 非法值 %r，回落默认 %d", MAX_ROWS_ENV_VAR, raw, DEFAULT_MAX_ROWS
        )
        return DEFAULT_MAX_ROWS
    return value


def _json_value(value: Any) -> Any:
    """numpy / pandas 标量转 JSON 安全值（Timestamp / Decimal 等转字符串）

    非有限浮点（inf / -inf / nan）转字符串（"inf" / "-inf" / "nan"），
    保证 json.dumps(..., allow_nan=False) 输出严格可解析 JSON。
    """
    item = getattr(value, "item", None)
    if callable(item):
        with contextlib.suppress(TypeError, ValueError):
            value = item()
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def infer_logical_type(series: pd.Series) -> str:
    """从值推断列的逻辑类型（dtype 字段取值）

    Args:
        series: 待推断列

    Returns:
        str: integer / float / string / boolean / decimal / datetime / date /
            mixed / empty 之一
    """
    inferred = pd.api.types.infer_dtype(series, skipna=True)
    return _INFER_DTYPE_TO_LOGICAL.get(inferred, "mixed")


def _precision_scale(series: pd.Series) -> tuple[int, int] | None:
    """从数值列的值推断 (precision, scale)（照 Shape _type 语义）

    Args:
        series: 非空数值值序列

    Returns:
        tuple[int, int] | None: (precision, scale)；无值时 None
    """
    max_precision = 0
    max_scale = 0
    seen = False
    for value in series:
        digits_tuple = Decimal(str(value)).normalize().as_tuple()
        digits, exp = digits_tuple[1], digits_tuple[2]
        if not isinstance(exp, int):
            # Infinity / NaN 的 as_tuple 指数非整数，不参与精度推断
            continue
        if exp >= 0:
            precision, scale = len(digits) + exp, 0
        else:
            scale = -exp
            precision = max(len(digits), scale)
        max_precision = max(max_precision, precision)
        max_scale = max(max_scale, scale)
        seen = True
    return (max_precision, max_scale) if seen else None


def _infer_sql_type(
    logical: str,
    string_length: dict[str, int] | None,
    precision_scale: dict[str, int] | None,
) -> str | None:
    """由逻辑类型与长度 / 精度明细推断 SQL/DDL 类型名（inferred_type 字段）

    全 NULL / 无值列（logical == "empty"）不误导为文本，返回 None（JSON null）。
    """
    if logical == "integer":
        return "integer"
    if logical == "float":
        return "double"
    if logical == "decimal":
        if precision_scale:
            return f"numeric({precision_scale['precision']},{precision_scale['scale']})"
        return "numeric"
    if logical == "string":
        if string_length:
            return f"varchar({string_length['max']})"
        return "varchar"
    if logical == "boolean":
        return "boolean"
    if logical == "datetime":
        return "timestamp"
    if logical == "date":
        return "date"
    if logical == "empty":
        return None
    return "text"


def _is_fk_candidate_name(name: str) -> bool:
    """严格 FK 候选命名口径：列名以 _id 结尾或整列名为 id（只圈扇出证据范围，非结论）"""
    lowered = name.lower()
    return lowered == "id" or lowered.endswith("_id")


class DataFrameProfiler:
    """DataFrame 画像器：产出证据 token 与置信度（不产出结论）"""

    def __init__(
        self,
        max_group_ratio: float = MAX_GROUP_RATIO,
        max_rows: int = DEFAULT_MAX_ROWS,
    ) -> None:
        """
        Args:
            max_group_ratio: FD 支持度阈值（决定子 distinct 组数 / 扫描行数
                ≤ 阈值才有支持度），默认 0.5
            max_rows: 画像扫描行数上限，超出只扫前 N 行并置 truncated
        """
        self.max_group_ratio = max_group_ratio
        self.max_rows = max_rows

    def profile_tables(
        self, dataframes: dict[str, pd.DataFrame]
    ) -> dict[str, dict[str, Any]]:
        """对多个 DataFrame 逐表画像"""
        return {name: self.profile(df) for name, df in dataframes.items()}

    def profile(self, df: pd.DataFrame) -> dict[str, Any]:
        """对单个 DataFrame 产出画像证据

        Args:
            df: 待画像 DataFrame

        Returns:
            dict: FRD §4 结构（row_count / scanned_rows / truncated /
                pair_evidence_skipped / columns / candidate_keys /
                functional_dependencies / fk_fanout）
        """
        row_count = len(df)
        truncated = row_count > self.max_rows
        scanned = df.head(self.max_rows) if truncated else df
        scanned_rows = len(scanned)
        pair_skipped = len(df.columns) > MAX_COLUMNS_FOR_PAIRS

        columns = [self._column_evidence(scanned, col, truncated) for col in df.columns]
        if scanned_rows == 0:
            # 0 行扫描无观测，不产出推断类证据
            return {
                "row_count": row_count,
                "scanned_rows": scanned_rows,
                "truncated": truncated,
                "pair_evidence_skipped": pair_skipped,
                "columns": columns,
                "candidate_keys": [],
                "functional_dependencies": [],
                "fk_fanout": [],
            }

        return {
            "row_count": row_count,
            "scanned_rows": scanned_rows,
            "truncated": truncated,
            "pair_evidence_skipped": pair_skipped,
            "columns": columns,
            "candidate_keys": self._candidate_keys(scanned, truncated, pair_skipped),
            "functional_dependencies": self._functional_dependencies(
                scanned, truncated, pair_skipped
            ),
            "fk_fanout": self._fk_fanout(scanned, truncated),
        }

    def _column_evidence(
        self, scanned: pd.DataFrame, col: str, truncated: bool
    ) -> dict[str, Any]:
        """列级证据：NULL 率 / distinct / 类型长度 / 小基数枚举值"""
        series = scanned[col]
        row_count = len(scanned)
        null_count = int(series.isna().sum())
        null_rate = round(null_count / row_count, 6) if row_count else 0.0
        non_null = series.dropna()
        cardinality = int(non_null.nunique())
        cardinality_ratio = round(cardinality / row_count, 6) if row_count else 0.0

        logical = infer_logical_type(series)
        string_length = None
        if logical == "string" and len(non_null):
            lengths = non_null.map(len)
            string_length = {"min": int(lengths.min()), "max": int(lengths.max())}
        precision_scale = None
        if logical == "decimal" and len(non_null):
            # 仅 decimal 列输出精度证据；float 的 str(float) 展开是噪声，置 null
            scale_pair = _precision_scale(non_null)
            if scale_pair is not None:
                precision_scale = {
                    "precision": scale_pair[0],
                    "scale": scale_pair[1],
                }

        enum_values = None
        if 0 < cardinality <= MAX_ENUM_VALUES:
            counts = non_null.value_counts()
            enum_values = [
                {
                    "value": _json_value(value),
                    "count": int(count),
                    "ratio": round(int(count) / row_count, 6),
                }
                for value, count in counts.items()
            ]
            enum_values.sort(key=lambda e: (-e["count"], str(e["value"])))

        return {
            "name": col,
            "dtype": logical,
            "inferred_type": _infer_sql_type(logical, string_length, precision_scale),
            "nullable": null_count > 0,
            "null_count": null_count,
            "null_rate": null_rate,
            "cardinality": cardinality,
            "cardinality_ratio": cardinality_ratio,
            "string_length": string_length,
            "precision_scale": precision_scale,
            "enum_values": enum_values,
            "evidence": [
                f"explore:null_rate={null_rate}",
                f"explore:cardinality={cardinality}",
            ],
            "confidence": 0.5 if truncated else 1.0,
        }

    def _candidate_keys(
        self, scanned: pd.DataFrame, truncated: bool, pair_skipped: bool
    ) -> list[dict[str, Any]]:
        """候选键证据：取值唯一且永不为空的最小列组"""
        cols = list(scanned.columns)
        max_key_size = 1 if pair_skipped else MAX_KEY_SIZE
        keys: list[tuple[str, ...]] = []
        for size in range(1, max_key_size + 1):
            for combo in combinations(cols, size):
                # 非最小：已含更小的键则不是候选键
                if any(set(key) < set(combo) for key in keys):
                    continue
                if self._is_unique_non_null(scanned, combo):
                    keys.append(combo)
        return [
            {
                "columns": list(key),
                "evidence": "explore:unique",
                "confidence": 0.5 if truncated else 1.0,
                "truncated": truncated,
            }
            for key in keys
        ]

    @staticmethod
    def _is_unique_non_null(scanned: pd.DataFrame, cols: tuple[str, ...]) -> bool:
        """列组取值唯一且不含 NULL"""
        for col in cols:
            if scanned[col].isna().any():
                return False
        return not scanned.duplicated(subset=list(cols)).any()

    def _functional_dependencies(
        self, scanned: pd.DataFrame, truncated: bool, pair_skipped: bool
    ) -> list[dict[str, Any]]:
        """精确 FD 证据：无违例组才报，剔除非最小 / 常量 / 键类决定子

        MAX_GROUPS 超限的决定子不报任何 FD（宁缺勿假：截断子集上的
        0 违例不能作全量证据）；非最小决定子判定按全量 scanned 重算。
        """
        cols = list(scanned.columns)
        row_count = len(scanned)
        cardinality = {col: int(scanned[col].dropna().nunique()) for col in cols}
        null_free = {col: not bool(scanned[col].isna().any()) for col in cols}
        # 决定子 / 被决定候选列：不含 NULL、非常量（常量列不参与 FD）
        eligible = [col for col in cols if null_free[col] and cardinality[col] >= 2]
        dependents = [col for col in cols if cardinality[col] >= 2]
        # 被决定列取值数（NULL 计一个值）：超组数必有违例，作基数预剪枝
        dep_value_count = {
            col: cardinality[col] + (0 if null_free[col] else 1) for col in dependents
        }

        max_det_size = 1 if pair_skipped else MAX_DETERMINANT
        results: list[dict[str, Any]] = []

        for size in range(1, max_det_size + 1):
            for det in combinations(eligible, size):
                group_ids = scanned.groupby(
                    list(det), sort=False, dropna=False
                ).ngroup()
                group_count = int(group_ids.max()) + 1
                # 键与键超集（组数 == 行数）不报；支持度 = 组数 / 扫描行数
                if group_count == row_count:
                    continue
                if group_count / row_count > self.max_group_ratio:
                    continue
                # MAX_GROUPS 组数上限：超出无法全量判违例，宁缺勿假不报
                if group_count > MAX_GROUPS:
                    continue

                # 违例矩阵只算被决定候选列（基数预剪枝后），且只算一趟 groupby
                deps = [
                    dep
                    for dep in dependents
                    if dep not in det and dep_value_count[dep] <= group_count
                ]
                if not deps:
                    continue
                violations = self._violations_map(scanned, group_ids, deps)

                for dep in deps:
                    if violations[dep] != 0:
                        continue
                    # 非最小决定子：真子集已决定该列则不报（全量重算）
                    if size > 1 and self._is_non_minimal(
                        scanned, det, dep, dep_value_count
                    ):
                        continue
                    results.append(
                        {
                            "determinant": list(det),
                            "dependent": dep,
                            "violating_groups": 0,
                            "determinant_groups": group_count,
                            "evidence": f"explore:fd={','.join(det)}->{dep}",
                            "confidence": 0.5 if truncated else 1.0,
                            "truncated": truncated,
                        }
                    )
        return results

    @staticmethod
    def _violations_map(
        scanned: pd.DataFrame, group_ids: pd.Series, cols: list[str]
    ) -> dict[str, int]:
        """给定分组下每列的违例组数（组内该列取值不唯一即为违例组）"""
        nun = scanned[cols].groupby(group_ids, sort=False).nunique(dropna=False)
        return {col: int((nun[col] > 1).sum()) for col in cols}

    @classmethod
    def _is_non_minimal(
        cls,
        scanned: pd.DataFrame,
        det: tuple[str, ...],
        dep: str,
        dep_value_count: dict[str, int],
    ) -> bool:
        """det 的某个真子集已精确决定 dep（非最小决定子）

        一律按全量 scanned 重算真子集，不复用任何截断子集结果。
        """
        for sub in combinations(det, len(det) - 1):
            sub_ids = scanned.groupby(list(sub), sort=False, dropna=False).ngroup()
            sub_groups = int(sub_ids.max()) + 1
            # 被决定列取值数超子集组数 → 该真子集必有违例，不构成非最小
            if dep_value_count[dep] > sub_groups:
                continue
            if cls._violations_map(scanned, sub_ids, [dep])[dep] == 0:
                return True
        return False

    def _fk_fanout(
        self, scanned: pd.DataFrame, truncated: bool
    ) -> list[dict[str, Any]]:
        """FK 候选命名列的扇出证据（按非 NULL 值分组的最大组行数 / 组数）

        条目字段 max_group_share（= max_group_size / scanned_rows）与构造参数
        max_group_ratio（FD 支持度阈值）不同名不同义，勿混。
        """
        row_count = len(scanned)
        results = []
        for col in scanned.columns:
            if not _is_fk_candidate_name(str(col)):
                continue
            counts = scanned[col].dropna().value_counts()
            max_group_size = int(counts.max()) if len(counts) else 0
            results.append(
                {
                    "column": col,
                    "distinct_group_count": len(counts),
                    "max_group_size": max_group_size,
                    "max_group_share": round(max_group_size / row_count, 6),
                    "evidence": f"explore:fanout={col}",
                    "confidence": 0.5 if truncated else 1.0,
                    "truncated": truncated,
                }
            )
        return results
