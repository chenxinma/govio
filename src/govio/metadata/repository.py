"""元数据仓储（MetadataRepository）—— CSV 降为导出格式后的元数据状态载体。

以 stdlib `sqlite3`（WAL）承载 6 节点 9 边的当前状态（`~/.govio/meta.sqlite3`，
`GOVIO_HOME` 可注入，零新依赖；round8 决策 D3）；业务键天然带数据源前缀全限定标识，
多项目共用仓储按 datasource 命名空间隔离；仓储丢失可由 `--output` CSV 或源重放重建
（`adopt_csv_dir` 即 CSV 收编通道，非唯一真源）。

接口（简报 §A4）：`apply(ChangeSet)` / `snapshot()` / `diff()` / `export_csv(dir)`；
增量计数由 `take_changes()` 取走清零（`import-delta.json` 机制的继任者）。

ChangeSet 为一等公民：`added/updated/skipped/deleted` 四分类。分类算法收编自
`cli/meta/merge.py` 消费的 `classify_rows`（算法不动），**分类键/动态列声明消费
graphmodel A.3 `diff_key` / `dynamic_attrs`**（不重复声明）。

A5 摄取波次与删除语义（docs/tasks/A5-ingest-waves-lifecycle/design.md）：

- `apply` 落库前整批校验 Wave 1–4 依赖与边引用完整性（`IngestViolationError`），
  校验先行 + 失败回滚，同批部分失败不落半态；
- `deleted` 由源侧事实（`SOURCE_FACT_ENTITIES`）的**范围内快照 diff** 产生，
  治理决策（贯标/关系/指标）永不自动删；deleted 仅进 import-report `changes`
  计数（D5 方案 A），图侧幽灵留 `--mode rebuild` 清理。

行序/列序逐字节等价依据（对 merge.py pandas 行为的逆向锁定，golden 为验收基准）：

- 行序：`concat([existing, new])` + `drop_duplicates(keep="last")` ≡「未触碰旧行原序在前、
  全部输入行（含 skipped）输入序在后」≡ 仓储 upsert 逐行删旧插新；
- 节点列序：concat 列并集 = 先见列序 + 新列追加 ≡ schemas 首见并集；
- 边列序：`known = 去重键 ∪ 本次输入列`，未知既有列丢弃、全空元数据列剔除 ≡
  schemas 按本次输入重建，导出时按当前行非空过滤；
- 值：存字符串（NaN/None 归一 ""），导出 `to_csv` 写字符串。
"""

import json
import os
import sqlite3
from collections import OrderedDict
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self

import pandas as pd

from ..graphmodel import (
    EDGE_SPECS,
    NODE_SPECS,
    ParsedEdgeCsv,
    ParsedNodeCsv,
    edge_csv_files,
    edge_end_header,
    edge_start_header,
    node_csv_files,
    node_id_header,
    parse_edge_csv,
    parse_node_csv,
)
from .node_id import assign_node_ids

# ChangeSet 四分类（A5 起 deleted 由源侧快照 diff 产生）
CHANGE_KEYS = ("added", "updated", "skipped", "deleted")

# 输入行分类三键（classify_rows / row_categories 口径；deleted 来自快照 diff，
# 不在输入行分类内）
ROW_CATEGORY_KEYS = ("added", "updated", "skipped")

# import-report.json `changes` 口径（A5 起四键含 deleted——简报授权的唯一输出形状扩展）
REPORT_CHANGE_KEYS = CHANGE_KEYS

# 摄取波次 DAG（简报 §A5 / 讨论稿 A.3）：实体 -> 波次；波次 -> 前置实体。
# wave 归属属 A5 领域知识，graphmodel 未声明（A5 禁改），暂落此处（待整合者同步）。
WAVE_ENTITIES: dict[str, int] = {
    "Datasource": 1,
    "PhysicalTable": 1,
    "Col": 1,
    "OWNS": 1,
    "HAS_COLUMN": 1,
    "Standard": 2,
    "COMPLIES_WITH": 3,
    "RELATES_TO": 4,
    "Metric": 4,
    "Dimension": 4,
    "USES_TABLE": 4,
    "REFERS_COLUMN": 4,
    "DERIVED_FROM": 4,
    "DIMENSION_USED": 4,
    "SUPERSEDES": 4,
}

# 波次前置实体（Wave 1 原子批次自洽；Wave 2 独立；Wave 3 依赖 Col；Wave 4 依赖 PT/Col）
WAVE_PREREQS: dict[int, tuple[str, ...]] = {
    1: (),
    2: (),
    3: ("Col",),
    4: ("PhysicalTable", "Col"),
}

# 波次违规提示语：缺哪个前置 Wave 就提示对应回补命令
_WAVE_COMMAND_HINTS = {1: "meta meta", 2: "meta std"}

# 删除语义二分（简报 §A5）：源侧事实随快照 diff 产生 deleted（含 Wave 1 结构边，
# 随端点同批退休）；治理决策（贯标/关系/指标）永不自动删
SOURCE_FACT_ENTITIES = frozenset(
    {"Datasource", "PhysicalTable", "Col", "Standard", "OWNS", "HAS_COLUMN"}
)

# Wave 1 节点业务键带数据源前缀（全限定标识），首段即命名空间（跨源不碰撞）
_DATASOURCE_KEYED_NODES = ("Datasource", "PhysicalTable", "Col")


class IngestViolationError(ValueError):
    """摄取校验失败（仓储层内核强制）：波次依赖违规或边引用完整性违规。"""


class WaveViolationError(IngestViolationError):
    """摄取波次违规：输入依赖的前置 Wave 实体尚未摄取。"""


class DanglingReferenceError(IngestViolationError):
    """引用完整性违规：边端点为空或引用不存在的节点。"""


DEFAULT_REPO_FILENAME = "meta.sqlite3"

_NODE_TYPES = frozenset(node_csv_files().values())
_EDGE_TYPES = frozenset(edge_csv_files().values())

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS entities (
    kind    TEXT NOT NULL,
    entity  TEXT NOT NULL,
    row_key TEXT NOT NULL,
    pos     INTEGER NOT NULL,
    payload TEXT NOT NULL,
    node_id TEXT,
    PRIMARY KEY (kind, entity, row_key)
);
CREATE TABLE IF NOT EXISTS schemas (
    kind    TEXT NOT NULL,
    entity  TEXT NOT NULL,
    columns TEXT NOT NULL,
    PRIMARY KEY (kind, entity)
);
CREATE TABLE IF NOT EXISTS pending_changes (
    kind     TEXT NOT NULL,
    entity   TEXT NOT NULL,
    category TEXT NOT NULL,
    count    INTEGER NOT NULL,
    PRIMARY KEY (kind, entity, category)
);
"""


def default_repo_path() -> Path:
    """仓储缺省路径：`$GOVIO_HOME/meta.sqlite3`，未设置时 `~/.govio/`（与 config.yaml 同级）。"""
    home = os.environ.get("GOVIO_HOME")
    base = Path(home) if home else Path.home() / ".govio"
    return base / DEFAULT_REPO_FILENAME


# ---------------------------------------------------------------------------
# 分类（收编自 metadata.import_report.classify_rows，算法不动）
# ---------------------------------------------------------------------------


def classify_rows(
    new_df: pd.DataFrame,
    existing_df: pd.DataFrame | None,
    key_cols: list[str],
) -> dict[str, int]:
    """按 key_cols 把本次输入的行与已有数据对比分类（新增/更新/跳过计数）。

    分类只依据本次输入的行：键不在已有数据中为新增；键存在且全部属性值
    相同为跳过；键存在但任一属性值不同为更新。属性值按字符串比较
    （NaN 视为空串）。`deleted` 不在输入行分类内（由仓储 `diff` 的快照 diff 产生）。

    Args:
        new_df: 本次输入（含 key 列）
        existing_df: 已有数据（None 或空表示全新导入）
        key_cols: 分类键列（消费 graphmodel diff_key；在 new_df 缺列时按在场键列，
            全缺则整批按新增计）

    Returns:
        {"added": n, "updated": n, "skipped": n}
    """
    counts = dict.fromkeys(ROW_CATEGORY_KEYS, 0)
    for category in row_categories(new_df, existing_df, key_cols):
        counts[category] += 1
    return counts


def row_categories(
    new_df: pd.DataFrame,
    existing_df: pd.DataFrame | None,
    key_cols: list[str],
    *,
    tolerate_attr_drift: bool = False,
) -> list[str]:
    """classify_rows 的行级形态（逐行分类，输入行序）：added / updated / skipped。

    计数与行级归属同源（单一实现）；`deleted` 由仓储 `diff` 的快照 diff 产生，
    不在输入行分类内。

    Args:
        tolerate_attr_drift: 属性比对只取输入∩已有列交集（Standard 等 pivot 动态列
            实体容忍属性 schema 漂移：列集增减不算更新，列值变化才算；消费
            graphmodel `NodeSpec.dynamic_attrs`）
    """
    if new_df is None or new_df.empty:
        return []
    keys = [c for c in key_cols if c in new_df.columns]
    if not keys or existing_df is None or existing_df.empty:
        return ["added"] * len(new_df)

    if tolerate_attr_drift:
        cols = list(
            dict.fromkeys(
                [*keys, *(c for c in new_df.columns if c in existing_df.columns)]
            )
        )
    else:
        cols = list(dict.fromkeys([*keys, *new_df.columns, *existing_df.columns]))
    # 先转 object 再填空串：float64 列直接 fillna("") 会触发 pandas 弃用告警
    new = new_df.reindex(columns=cols).astype("object").fillna("").astype(str)
    existing = existing_df.reindex(columns=cols).astype("object").fillna("").astype(str)
    key_idx = [cols.index(c) for c in keys]
    attr_idx = [i for i in range(len(cols)) if i not in key_idx]

    seen: dict[tuple[str, ...], tuple[str, ...]] = {}
    for row in existing.itertuples(index=False, name=None):
        seen[tuple(row[i] for i in key_idx)] = tuple(row[i] for i in attr_idx)
    categories: list[str] = []
    for row in new.itertuples(index=False, name=None):
        key = tuple(row[i] for i in key_idx)
        if key not in seen:
            categories.append("added")
        elif seen[key] == tuple(row[i] for i in attr_idx):
            categories.append("skipped")
        else:
            categories.append("updated")
    return categories


# ---------------------------------------------------------------------------
# ChangeSet（四分类一等公民）
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EntityChanges:
    """单实体一次导入的四分类增量。

    rows 为本次输入行（原序，apply 按此序重放）；categories 逐行分类，
    与 rows 等长（仅输入行三键）。deleted_rows 为范围内快照 diff 消失的旧行
    （源侧事实，apply 移除其状态键；治理决策恒空）。四分类视图由此派生。
    """

    entity: str
    rows: pd.DataFrame
    categories: tuple[str, ...]
    deleted_rows: pd.DataFrame = field(default_factory=pd.DataFrame)

    def counts(self) -> dict[str, int]:
        counts = dict.fromkeys(CHANGE_KEYS, 0)
        for category in self.categories:
            counts[category] += 1
        counts["deleted"] = len(self.deleted_rows)
        return counts

    def rows_of(self, category: str) -> pd.DataFrame:
        if category == "deleted":
            return self.deleted_rows.reset_index(drop=True)
        idx = [i for i, c in enumerate(self.categories) if c == category]
        return self.rows.iloc[idx].reset_index(drop=True)

    @property
    def added(self) -> pd.DataFrame:
        return self.rows_of("added")

    @property
    def updated(self) -> pd.DataFrame:
        return self.rows_of("updated")

    @property
    def skipped(self) -> pd.DataFrame:
        return self.rows_of("skipped")

    @property
    def deleted(self) -> pd.DataFrame:
        return self.rows_of("deleted")


@dataclass(frozen=True)
class ChangeSet:
    """一次导入的全部增量：nodes / edges 各实体的四分类。"""

    nodes: dict[str, EntityChanges]
    edges: dict[str, EntityChanges]

    def report_changes(self) -> dict[str, dict]:
        """import-report.json 的 `changes` 结构（四键口径：added/updated/skipped/deleted）。"""
        changes: dict[str, dict] = {
            "nodes": {},
            "edges": {},
            "totals": dict.fromkeys(REPORT_CHANGE_KEYS, 0),
        }
        for category, group in (("nodes", self.nodes), ("edges", self.edges)):
            for name, entity_changes in group.items():
                counts = entity_changes.counts()
                entry = {k: counts[k] for k in REPORT_CHANGE_KEYS}
                changes[category][name] = entry
                for k in REPORT_CHANGE_KEYS:
                    changes["totals"][k] += entry[k]
        return changes


# ---------------------------------------------------------------------------
# graphmodel 声明消费（分类键 / 身份键，不重复声明）
# ---------------------------------------------------------------------------


def node_spec(node_type: str):
    for spec in NODE_SPECS:
        if spec.node_type == node_type:
            return spec
    raise ValueError(f"未知节点类型: {node_type}")


def edge_spec(edge_type: str):
    for spec in EDGE_SPECS:
        if spec.edge_type == edge_type:
            return spec
    raise ValueError(f"未知边类型: {edge_type}")


def classify_key_cols(kind: str, entity: str) -> list[str]:
    """分类键列（A.3 diff_key；边 source/target 占位符映射为端点列表头）。"""
    if kind == "nodes":
        return list(node_spec(entity).diff_key)
    spec = edge_spec(entity)
    keys: list[str] = []
    for key in spec.diff_key:
        if key == "source":
            keys.append(edge_start_header(entity))
        elif key == "target":
            keys.append(edge_end_header(entity))
        else:
            keys.append(key)
    return keys


def entity_kind(entity: str) -> str:
    """实体名 -> 'nodes' / 'edges'。"""
    if entity in _NODE_TYPES:
        return "nodes"
    if entity in _EDGE_TYPES:
        return "edges"
    raise ValueError(f"未知实体类型: {entity}")


# ---------------------------------------------------------------------------
# 值归一（仓储只存字符串，导出即逐字节）
# ---------------------------------------------------------------------------


def _cell(value: Any) -> str:
    """单元格值归一为字符串：NaN/None/NaT -> ''，其余 str()。"""
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value)


def _row_payload(row: pd.Series, cols: list[str]) -> dict[str, str]:
    return {c: _cell(row[c]) if c in row.index else "" for c in cols}


def _namespace(key: str) -> str:
    """数据源命名空间：全限定标识 `<datasource>.…` 的首段（datasource_name 约定不含点）。"""
    return key.split(".", 1)[0]


def _key_tuples(df: pd.DataFrame, cols: list[str]) -> list[tuple[str, ...]]:
    """按 cols 提取逐行键元组（字符串归一，与 row_categories 的键口径一致）。"""
    sub = df.reindex(columns=cols).astype("object").fillna("").astype(str)
    return list(sub.itertuples(index=False, name=None))


def _node_row_key(entity: str, row: pd.Series) -> str:
    """节点状态键（_upsert / _remove_deleted 同口径）：业务键，空则回退 node_id。"""
    identity = node_spec(entity).business_key
    key = _cell(row[identity]) if identity in row.index else ""
    if not key:
        key = _cell(row["node_id"]) if "node_id" in row.index else ""
    return key


def _edge_row_key(row: pd.Series, dedup_cols: list[str]) -> str:
    """边状态键（_upsert / _remove_deleted 同口径）：去重键列值 JSON 元组。"""
    return json.dumps(
        [_cell(row[c]) if c in row.index else "" for c in dedup_cols],
        ensure_ascii=False,
    )


# ---------------------------------------------------------------------------
# CSV 目录读取（parse_*_csv 的容错包装 + 历史产物治愈；adopt 与报告共用口径）
# ---------------------------------------------------------------------------


def _heal_node_df(df: pd.DataFrame, node_type: str) -> pd.DataFrame:
    """节点历史产物治愈（收编 `_load_csv_with_node_ids` 的读侧行为）→ [:ID(T), *属性]。

    `:ID(...)` 与 `node_id` 双列并存时以 node_id 为准去重；完全缺 ID 列但业务键
    列在场时重新生成 node_id。治愈只作用于内存行，导出由 export_csv 产规范表头。
    """
    id_col = node_id_header(node_type)
    if id_col in df.columns and "node_id" in df.columns:
        out = df.drop(columns=[id_col]).rename(columns={"node_id": id_col})
    elif id_col in df.columns:
        out = df
    else:
        key_col = node_spec(node_type).business_key
        if key_col not in df.columns:
            raise ValueError(f"{node_type} 缺少 {id_col} 与业务键列 {key_col}")
        out = df.copy()
        assign_node_ids(out, node_type, key_col)
        out = out.rename(columns={"node_id": id_col})
        out.insert(0, id_col, out.pop(id_col))
    prop_cols = [c for c in out.columns if c != id_col]
    return out[[id_col, *prop_cols]]


def _read_node_df(path: Path, node_type: str) -> pd.DataFrame:
    """读节点 CSV 并治愈（表头规范走 parse_*_csv；缺 ID 列的旧产物按业务键重生成）。"""
    try:
        return _heal_node_df(parse_node_csv(path).df, node_type)
    except ValueError:
        # 缺 :ID 列的旧产物：parse 拒绝后按业务键治愈（_load_csv_with_node_ids 同口径）
        return _heal_node_df(pd.read_csv(path, dtype=str).fillna(""), node_type)


def read_csv_dir(csv_dir: Path) -> dict[str, ParsedNodeCsv | ParsedEdgeCsv]:
    """读取目录下固定文件名的节点/边 CSV（表头不合约定或不可读时跳过，口径不变）。

    Returns:
        {文件名: ParsedNodeCsv / ParsedEdgeCsv}（只含成功解析的文件；值为字符串，
        节点 ID 列已治愈归一）
    """
    frames: dict[str, ParsedNodeCsv | ParsedEdgeCsv] = {}
    for filename, node_type in node_csv_files().items():
        path = csv_dir / filename
        if not path.exists():
            continue
        try:
            df = _read_node_df(path, node_type)
        except (ValueError, OSError, UnicodeDecodeError, pd.errors.ParserError):
            continue
        id_col = node_id_header(node_type)
        frames[filename] = ParsedNodeCsv(
            node_type=node_type,
            id_col=id_col,
            prop_cols=tuple(c for c in df.columns if c != id_col),
            df=df,
        )
    for filename, edge_type in edge_csv_files().items():
        path = csv_dir / filename
        if not path.exists():
            continue
        try:
            parsed = parse_edge_csv(path)
        except (ValueError, OSError, UnicodeDecodeError, pd.errors.ParserError):
            continue
        start_col = edge_start_header(edge_type)
        end_col = edge_end_header(edge_type)
        df = parsed.df.rename(
            columns={parsed.start_col: start_col, parsed.end_col: end_col}
        )
        frames[filename] = ParsedEdgeCsv(
            source_type=edge_spec(edge_type).source,
            target_type=edge_spec(edge_type).target,
            start_col=start_col,
            end_col=end_col,
            prop_cols=tuple(c for c in df.columns if c not in (start_col, end_col)),
            df=df,
        )
    return frames


# ---------------------------------------------------------------------------
# MetadataRepository
# ---------------------------------------------------------------------------

# 实体状态：(列序, row_key -> (node_id, payload))，dict 插入序 = 行序
_EntityState = "OrderedDict[str, tuple[str, dict[str, str]]]"


class MetadataRepository:
    """SQLite 承载的元数据仓储：状态（entities/schemas）+ 增量累计（pending_changes）。"""

    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path) if path else default_repo_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, timeout=30)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(_SCHEMA_SQL)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- 状态读取 -----------------------------------------------------------

    def _state(self, kind: str, entity: str) -> tuple[list[str], _EntityState]:
        cols_row = self._conn.execute(
            "SELECT columns FROM schemas WHERE kind=? AND entity=?", (kind, entity)
        ).fetchone()
        columns: list[str] = json.loads(cols_row[0]) if cols_row else []
        rows: _EntityState = OrderedDict()
        for row_key, payload, node_id in self._conn.execute(
            "SELECT row_key, payload, node_id FROM entities "
            "WHERE kind=? AND entity=? ORDER BY pos",
            (kind, entity),
        ):
            rows[row_key] = (node_id or "", json.loads(payload))
        return columns, rows

    def _has_entity(self, kind: str, entity: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM schemas WHERE kind=? AND entity=?", (kind, entity)
        ).fetchone()
        return row is not None

    def _existing_frame(self, kind: str, entity: str) -> pd.DataFrame | None:
        """当前状态的对比视图（节点含 node_id 列，与 merge 读既有 CSV 同构）。"""
        columns, rows = self._state(kind, entity)
        if not rows:
            return None
        data = []
        for node_id, payload in rows.values():
            record = {c: payload.get(c, "") for c in columns}
            if kind == "nodes":
                record["node_id"] = node_id
            data.append(record)
        col_order = ["node_id", *columns] if kind == "nodes" else list(columns)
        return pd.DataFrame(data).reindex(columns=col_order).fillna("")

    def snapshot(self) -> dict[str, ParsedNodeCsv | ParsedEdgeCsv]:
        """当前状态快照：{文件名: Parsed*}，与 parse_*_csv(export 产物) 同构。

        值为字符串（缺列补 ''），行序 = 导出行序；只含已登记实体
        （与「只有被写过的 CSV 文件才存在」同口径）。
        """
        frames: dict[str, ParsedNodeCsv | ParsedEdgeCsv] = {}
        for filename, node_type in node_csv_files().items():
            if not self._has_entity("nodes", node_type):
                continue
            columns, rows = self._state("nodes", node_type)
            id_col = node_id_header(node_type)
            data = [
                {id_col: node_id, **{c: payload.get(c, "") for c in columns}}
                for node_id, payload in rows.values()
            ]
            frames[filename] = ParsedNodeCsv(
                node_type=node_type,
                id_col=id_col,
                prop_cols=tuple(columns),
                df=pd.DataFrame(data, columns=[id_col, *columns]),
            )
        for filename, edge_type in edge_csv_files().items():
            if not self._has_entity("edges", edge_type):
                continue
            columns, rows = self._state("edges", edge_type)
            start_col = edge_start_header(edge_type)
            end_col = edge_end_header(edge_type)
            prop_cols = tuple(c for c in columns if c not in (start_col, end_col))
            data = [
                {c: payload.get(c, "") for c in columns} for _, payload in rows.values()
            ]
            frames[filename] = ParsedEdgeCsv(
                source_type=edge_spec(edge_type).source,
                target_type=edge_spec(edge_type).target,
                start_col=start_col,
                end_col=end_col,
                prop_cols=prop_cols,
                df=pd.DataFrame(data, columns=columns),
            )
        return frames

    def node_frame(self, node_type: str) -> pd.DataFrame | None:
        """节点当前状态（node_id + 属性列，输入序），供跨 step 引用。

        取代 `_load_csv_with_node_ids` 的读侧行为；返回 None 表示尚无该类节点。
        """
        if not self._has_entity("nodes", node_type):
            return None
        columns, rows = self._state("nodes", node_type)
        data = [
            {"node_id": node_id, **{c: payload.get(c, "") for c in columns}}
            for node_id, payload in rows.values()
        ]
        return pd.DataFrame(data, columns=["node_id", *columns])

    def peek_changes(self, entities: Collection[str] | None = None) -> dict[str, dict]:
        """只读增量累计，返回报告用 changes 结构（四键，含 totals），不清零。

        易失败动作（写报告）前用 peek，成功后用 take_changes 清零，
        失败时增量计数不丢（PR#29 评审）。

        Args:
            entities: 只取这些实体的增量（`meta graph --only` 部分刷写时
                不把未选中实体的会话增量算进本轮报告）；None = 全部
        """
        rows = self._conn.execute(
            "SELECT kind, entity, category, count FROM pending_changes ORDER BY rowid"
        ).fetchall()
        return self._collect_changes(rows, entities)

    def take_changes(self, entities: Collection[str] | None = None) -> dict[str, dict]:
        """取走并清零增量累计，返回报告用 changes 结构（四键，含 totals）。

        Args:
            entities: 只取走并清零这些实体的增量，其余实体的增量保留给下一次
                报告（`meta graph --only` 不订阅未选中实体）；None = 全部
        """
        rows = self._conn.execute(
            "SELECT kind, entity, category, count FROM pending_changes ORDER BY rowid"
        ).fetchall()
        if entities is None:
            self._conn.execute("DELETE FROM pending_changes")
        else:
            names = list(dict.fromkeys(entities))
            if names:
                placeholders = ", ".join("?" * len(names))
                self._conn.execute(
                    f"DELETE FROM pending_changes WHERE entity IN ({placeholders})",
                    names,
                )
        self._conn.commit()
        return self._collect_changes(rows, entities)

    @staticmethod
    def _collect_changes(
        rows: list, entities: Collection[str] | None = None
    ) -> dict[str, dict]:
        selected = None if entities is None else set(entities)
        changes: dict[str, dict] = {
            "nodes": {},
            "edges": {},
            "totals": dict.fromkeys(REPORT_CHANGE_KEYS, 0),
        }
        for kind, entity, category, count in rows:
            if category not in REPORT_CHANGE_KEYS:
                continue
            if selected is not None and entity not in selected:
                continue
            entry = changes[kind].setdefault(
                entity, dict.fromkeys(REPORT_CHANGE_KEYS, 0)
            )
            entry[category] += count
            changes["totals"][category] += count
        return changes

    # -- diff / apply -------------------------------------------------------

    def diff(self, frames: Mapping[str, pd.DataFrame]) -> ChangeSet:
        """把本次输入行对当前状态分类（不落库）→ ChangeSet。

        输入行按 A.3 diff_key 分 added/updated/skipped；源侧事实
        （SOURCE_FACT_ENTITIES）另按**范围内快照 diff** 计 deleted（本次输入即
        覆盖范围内的现状：范围内已有键不在输入 = 消失，apply 移除其状态键）。
        Wave 1 范围 = 输入行推导的数据源命名空间（跨源不碰撞）；Standard 全量
        快照；治理决策永不自动删（deleted 恒空）。

        Args:
            frames: {实体名: DataFrame}（节点 df 带 node_id 列；边 df 为规范端点列）
        """
        ns_maps = self._node_namespaces(frames)
        covered = self._covered_namespaces(frames, ns_maps)
        nodes: dict[str, EntityChanges] = {}
        edges: dict[str, EntityChanges] = {}
        for entity, new_df in frames.items():
            kind = entity_kind(entity)
            rows = new_df.reset_index(drop=True)
            key_cols = classify_key_cols(kind, entity)
            existing = self._existing_frame(kind, entity)
            categories = row_categories(
                rows,
                existing,
                key_cols,
                tolerate_attr_drift=(
                    kind == "nodes" and node_spec(entity).dynamic_attrs
                ),
            )
            deleted_rows = self._snapshot_deleted(
                kind, entity, rows, existing, key_cols, covered, ns_maps
            )
            entity_changes = EntityChanges(
                entity=entity,
                rows=rows,
                categories=tuple(categories),
                deleted_rows=deleted_rows,
            )
            (nodes if kind == "nodes" else edges)[entity] = entity_changes
        return ChangeSet(nodes=nodes, edges=edges)

    def apply(self, changeset: ChangeSet, *, record_changes: bool = True) -> None:
        """落库：整批校验先行（Wave 依赖 + 边引用完整性），失败不落半态。

        校验全部通过后才开始写：按输入行序 upsert（命中即删旧插新=行移动到
        末尾，与 merge 同序）、移除快照 diff 的 deleted 行键、更新列序、累计
        增量计数；写路径任何异常回滚（同批部分失败不落半态）。

        skipped 行同样重放（merge 的 drop_duplicates(keep="last") 把输入行整批
        移到末尾，与分类结果无关）。deleted 仅影响仓储状态与报告计数，图侧
        幽灵留待 `--mode rebuild` 清理（D5 方案 A，不做物理删/墓碑）。
        """
        self._validate_changeset(changeset)
        try:
            for kind, group in (("nodes", changeset.nodes), ("edges", changeset.edges)):
                for entity_changes in group.values():
                    self._upsert(kind, entity_changes.entity, entity_changes.rows)
                    self._remove_deleted(
                        kind, entity_changes.entity, entity_changes.deleted_rows
                    )
                    if record_changes:
                        self._record_pending(kind, entity_changes)
            self._conn.commit()
        except BaseException:
            self._conn.rollback()
            raise

    # -- 摄取校验（Wave DAG + 引用完整性，apply 内核强制） --------------------

    def _validate_changeset(self, changeset: ChangeSet) -> None:
        """落库前整批校验：波次门 + 边引用完整性（违规抛 IngestViolationError）。"""
        self._check_waves(changeset)
        self._check_references(changeset)

    def _check_waves(self, changeset: ChangeSet) -> None:
        """波次门：实体的前置 Wave 实体须在「状态 ∪ 同批」中非空。

        违规错误报缺哪个前置 Wave 的什么实体（简报 §A5 验收①）。
        """
        batch_present = {
            entity
            for group in (changeset.nodes, changeset.edges)
            for entity, ec in group.items()
            if not ec.rows.empty
        }
        violations: list[str] = []
        missing_waves: set[int] = set()
        for group in (changeset.nodes, changeset.edges):
            for entity in group:
                if group[entity].rows.empty:
                    continue
                wave = WAVE_ENTITIES.get(entity)
                if wave is None:
                    raise IngestViolationError(
                        f"实体 {entity} 未声明摄取波次（WAVE_ENTITIES 需与 graphmodel 同步）"
                    )
                missing = [
                    p
                    for p in WAVE_PREREQS[wave]
                    if p not in batch_present and not self._has_rows(entity_kind(p), p)
                ]
                if not missing:
                    continue
                by_wave: dict[int, list[str]] = {}
                for p in missing:
                    by_wave.setdefault(WAVE_ENTITIES[p], []).append(p)
                    missing_waves.add(WAVE_ENTITIES[p])
                deps = "、".join(
                    f"Wave {w} 的 {'、'.join(ps)}" for w, ps in sorted(by_wave.items())
                )
                violations.append(f"{entity}（Wave {wave}）依赖 {deps}，尚未摄取")
        if violations:
            hints = [
                _WAVE_COMMAND_HINTS[w]
                for w in sorted(missing_waves)
                if w in _WAVE_COMMAND_HINTS
            ]
            tail = f"；请先运行 {'、'.join(hints)}" if hints else ""
            raise WaveViolationError("摄取波次违规: " + "；".join(violations) + tail)

    def _check_references(self, changeset: ChangeSet) -> None:
        """边引用完整性：端点 ID 非空且存在于「状态 ∪ 同批」节点 ID 集。"""
        edge_items = [
            (entity, ec) for entity, ec in changeset.edges.items() if not ec.rows.empty
        ]
        if not edge_items:
            return
        available = self._available_node_ids(changeset)
        for entity, ec in edge_items:
            spec = edge_spec(entity)
            endpoints = (
                (edge_start_header(entity), spec.source),
                (edge_end_header(entity), spec.target),
            )
            for col, _ in endpoints:
                if col not in ec.rows.columns:
                    raise DanglingReferenceError(
                        f"引用完整性违规: {entity} 缺边端点列 {col}"
                    )
            for pos, (_, row) in enumerate(ec.rows.iterrows(), start=1):
                for col, node_type in endpoints:
                    value = _cell(row[col])
                    if not value:
                        raise DanglingReferenceError(
                            f"引用完整性违规: {entity} 第{pos}行 边端点 {col} 为空"
                        )
                    if value not in available.get(node_type, set()):
                        raise DanglingReferenceError(
                            f"引用完整性违规: {entity} 第{pos}行 "
                            f"{col}='{value}' 引用不存在的 {node_type} 节点"
                        )

    def _available_node_ids(self, changeset: ChangeSet) -> dict[str, set[str]]:
        """可用节点 ID 集（每节点类型）：状态 ∪ 本批输入节点行。"""
        available: dict[str, set[str]] = {}
        for spec in NODE_SPECS:
            ids = {
                node_id
                for node_id, _ in self._state("nodes", spec.node_type)[1].values()
                if node_id
            }
            ec = changeset.nodes.get(spec.node_type)
            if ec is not None and not ec.rows.empty and "node_id" in ec.rows.columns:
                ids.update(_cell(v) for v in ec.rows["node_id"] if _cell(v))
            available[spec.node_type] = ids
        return available

    def _has_rows(self, kind: str, entity: str) -> bool:
        """实体当前状态是否有行（波次门的「已摄取」判定）。"""
        return bool(self._state(kind, entity)[1])

    # -- 快照 diff 范围（数据源命名空间） -----------------------------------

    def _node_namespaces(
        self, frames: Mapping[str, pd.DataFrame]
    ) -> dict[str, dict[str, str]]:
        """node_type -> {node_id: 命名空间}（状态 ∪ 本批输入，diff 时点）。"""
        maps: dict[str, dict[str, str]] = {}
        for spec in NODE_SPECS:
            entries: dict[str, str] = {}
            identity = spec.business_key
            for row_key, (node_id, payload) in self._state("nodes", spec.node_type)[
                1
            ].items():
                if node_id:
                    entries[node_id] = _namespace(payload.get(identity, "") or row_key)
            df = frames.get(spec.node_type)
            if df is not None and not df.empty and "node_id" in df.columns:
                for _, row in df.iterrows():
                    node_id = _cell(row["node_id"])
                    if not node_id:
                        continue
                    key = _cell(row[identity]) if identity in df.columns else ""
                    entries[node_id] = _namespace(key or node_id)
            maps[spec.node_type] = entries
        return maps

    def _covered_namespaces(
        self,
        frames: Mapping[str, pd.DataFrame],
        ns_maps: dict[str, dict[str, str]],
    ) -> set[str]:
        """本次 diff 调用覆盖的数据源命名空间（输入行推导）。

        Wave 1 节点键首段 + 输入边行端点（经 node_id 解析）的键首段。
        """
        covered: set[str] = set()
        for entity, df in frames.items():
            if entity not in _DATASOURCE_KEYED_NODES:
                continue
            key_col = classify_key_cols("nodes", entity)[0]
            if key_col not in df.columns:
                continue
            covered.update(
                ns for ns in (_namespace(_cell(v)) for v in df[key_col]) if ns
            )
        for entity, df in frames.items():
            if entity not in SOURCE_FACT_ENTITIES or entity_kind(entity) != "edges":
                continue
            spec = edge_spec(entity)
            for col, node_type in (
                (edge_start_header(entity), spec.source),
                (edge_end_header(entity), spec.target),
            ):
                if col not in df.columns:
                    continue
                for value in df[col]:
                    ns = ns_maps.get(node_type, {}).get(_cell(value))
                    if ns:
                        covered.add(ns)
        return covered

    def _snapshot_deleted(
        self,
        kind: str,
        entity: str,
        new_df: pd.DataFrame,
        existing_df: pd.DataFrame | None,
        key_cols: list[str],
        covered: set[str],
        ns_maps: dict[str, dict[str, str]],
    ) -> pd.DataFrame:
        """范围内快照 diff 的 deleted 行（旧状态行；治理决策恒空）。

        源侧事实已有键不在本次输入且在覆盖范围内 → deleted。Standard 全量
        快照（standard_id 无数据源前缀）；Wave 1 行限定在覆盖命名空间内。
        键列不全无法判定消失时保守不删。
        """
        if existing_df is None or existing_df.empty:
            return pd.DataFrame()
        if entity not in SOURCE_FACT_ENTITIES:
            return existing_df.iloc[0:0]
        if not all(c in new_df.columns for c in key_cols) or not all(
            c in existing_df.columns for c in key_cols
        ):
            return existing_df.iloc[0:0]
        new_keys = set(_key_tuples(new_df, key_cols))
        positions = [
            pos
            for pos, key in enumerate(_key_tuples(existing_df, key_cols))
            if key not in new_keys
            and self._key_in_snapshot_scope(kind, entity, key, covered, ns_maps)
        ]
        return existing_df.iloc[positions].reset_index(drop=True)

    def _key_in_snapshot_scope(
        self,
        kind: str,
        entity: str,
        key: tuple[str, ...],
        covered: set[str],
        ns_maps: dict[str, dict[str, str]],
    ) -> bool:
        """已有键是否在本次快照覆盖范围内（Standard 恒是；Wave 1 按命名空间）。"""
        if entity == "Standard":
            return True
        if kind == "nodes":
            return _namespace(key[0]) in covered
        spec = edge_spec(entity)
        for value, node_type in ((key[0], spec.source), (key[1], spec.target)):
            ns = ns_maps.get(node_type, {}).get(value)
            if ns is not None and ns in covered:
                return True
        return False

    def _remove_deleted(self, kind: str, entity: str, deleted: pd.DataFrame) -> None:
        """把快照 diff 的 deleted 行键移出状态（仓储=状态真源，导出随缩）。"""
        if deleted is None or deleted.empty:
            return
        columns, state = self._state(kind, entity)
        if kind == "nodes":
            keys = {_node_row_key(entity, row) for _, row in deleted.iterrows()}
        else:
            key_cols = classify_key_cols("edges", entity)
            dedup_cols = [c for c in key_cols if c in deleted.columns or c in columns]
            keys = {_edge_row_key(row, dedup_cols) for _, row in deleted.iterrows()}
        dropped = False
        for key in keys:
            if state.pop(key, None) is not None:
                dropped = True
        if dropped:
            self._save_state(kind, entity, columns, state)

    def adopt_csv_dir(self, csv_dir: Path) -> None:
        """把 `--output` 目录现状收编进仓储（不计入增量）。

        手工/旧产物目录与「仓储丢失由 CSV 重建」的同一通道；解析口径同
        read_csv_dir（表头不合约定跳过，节点历史产物治愈）。
        """
        for filename, parsed in read_csv_dir(csv_dir).items():
            entity = filename.removesuffix(".csv")
            kind = entity_kind(entity)
            df = (
                parsed.df.rename(columns={parsed.id_col: "node_id"})
                if isinstance(parsed, ParsedNodeCsv)
                else parsed.df
            )
            self._upsert(kind, entity, df)
        self._conn.commit()

    # -- 落库内核 -----------------------------------------------------------

    def _upsert(self, kind: str, entity: str, rows: pd.DataFrame) -> None:
        columns, state = self._state(kind, entity)
        if kind == "nodes":
            input_cols = [c for c in rows.columns if c != "node_id"]
            # 节点列序 = 先见列序 + 新列追加（concat 列并集口径）
            for c in input_cols:
                if c not in columns:
                    columns.append(c)
            for _, row in rows.iterrows():
                key = _node_row_key(entity, row)
                state.pop(key, None)
                state[key] = (
                    _cell(row["node_id"]) if "node_id" in rows.columns else "",
                    _row_payload(row, columns),
                )
        else:
            key_cols = classify_key_cols("edges", entity)
            dedup_cols = [c for c in key_cols if c in rows.columns or c in columns]
            input_cols = list(rows.columns)
            # 边列序 = 去重键置首 + 本次输入元数据列（输入序）；未知既有列丢弃
            merged_cols = [c for c in dedup_cols if c in set(input_cols) | set(columns)]
            merged_cols += [c for c in input_cols if c not in merged_cols]
            for _, row in rows.iterrows():
                key = _edge_row_key(row, dedup_cols)
                state.pop(key, None)
                state[key] = ("", _row_payload(row, merged_cols))
            # 未知既有列随列丢弃（merge 先 drop 未知列再合并，旧值不复活）
            for row_key in state:
                node_id, payload = state[row_key]
                state[row_key] = (
                    node_id,
                    {c: payload.get(c, "") for c in merged_cols},
                )
            columns = self._edge_columns(merged_cols, dedup_cols, state)
        self._save_state(kind, entity, columns, state)

    @staticmethod
    def _edge_columns(
        merged_cols: list[str],
        dedup_cols: list[str],
        state: _EntityState,
    ) -> list[str]:
        """边导出列序：去重键（置首）+ 非空元数据列；全空元数据列剔除（merge 同口径）。"""
        kept: list[str] = []
        for col in merged_cols:
            if col in dedup_cols or any(
                payload.get(col, "") for _, payload in state.values()
            ):
                kept.append(col)
        return kept

    def _save_state(
        self,
        kind: str,
        entity: str,
        columns: list[str],
        state: _EntityState,
    ) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO schemas (kind, entity, columns) VALUES (?, ?, ?)",
            (kind, entity, json.dumps(columns, ensure_ascii=False)),
        )
        self._conn.execute(
            "DELETE FROM entities WHERE kind=? AND entity=?", (kind, entity)
        )
        for pos, (row_key, (node_id, payload)) in enumerate(state.items()):
            self._conn.execute(
                "INSERT INTO entities (kind, entity, row_key, pos, payload, node_id) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    kind,
                    entity,
                    row_key,
                    pos,
                    json.dumps(payload, ensure_ascii=False),
                    node_id or None,
                ),
            )

    def _record_pending(self, kind: str, entity_changes: EntityChanges) -> None:
        for category, count in entity_changes.counts().items():
            self._conn.execute(
                "UPDATE pending_changes SET count = count + ? "
                "WHERE kind=? AND entity=? AND category=?",
                (count, kind, entity_changes.entity, category),
            )
            if self._conn.execute("SELECT changes()").fetchone()[0] == 0:
                self._conn.execute(
                    "INSERT INTO pending_changes (kind, entity, category, count) "
                    "VALUES (?, ?, ?, ?)",
                    (kind, entity_changes.entity, category, count),
                )

    # -- 导出 ---------------------------------------------------------------

    def export_csv(self, output: Path) -> list[Path]:
        """把当前状态导出为 CSV（节点 :ID(T) 置首；to_csv(index=False)，与 merge 产物同字节）。

        只写已登记实体（与「只有被写过的 CSV 文件才存在」同口径）。

        Returns:
            写出的文件路径列表（声明顺序）
        """
        output.mkdir(parents=True, exist_ok=True)
        written: list[Path] = []
        for filename, parsed in self.snapshot().items():
            path = output / filename
            parsed.df.to_csv(path, index=False)
            written.append(path)
        return written
