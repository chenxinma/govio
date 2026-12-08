"""元数据仓储（MetadataRepository）—— CSV 降为导出格式后的元数据状态载体。

以 stdlib `sqlite3`（WAL）承载 6 节点 9 边的当前状态（`~/.govio/meta.sqlite3`，
`GOVIO_HOME` 可注入，零新依赖；round8 决策 D3）；业务键天然带数据源前缀全限定标识，
多项目共用仓储按 datasource 命名空间隔离；仓储丢失可由 `--output` CSV 或源重放重建
（`adopt_csv_dir` 即 CSV 收编通道，非唯一真源）。

接口（简报 §A4）：`apply(ChangeSet)` / `snapshot()` / `diff()` / `export_csv(dir)`；
增量计数由 `take_changes()` 取走清零（`import-delta.json` 机制的继任者）。

ChangeSet 为一等公民：`added/updated/skipped/deleted` 四分类。分类算法收编自
`cli/meta/merge.py` 消费的 `classify_rows`（算法不动），**分类键消费 graphmodel A.3
`diff_key` 声明**（不重复声明）；`deleted` 本步恒空（A5 才做删除语义二分）。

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
from collections.abc import Mapping
from dataclasses import dataclass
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

# ChangeSet 四分类（A5 起 deleted 才会产生）
CHANGE_KEYS = ("added", "updated", "skipped", "deleted")

# import-report.json `changes` 口径（逐字节兼容：三键，不含 deleted）
REPORT_CHANGE_KEYS = ("added", "updated", "skipped")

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
    （NaN 视为空串）。

    Args:
        new_df: 本次输入（含 key 列）
        existing_df: 已有数据（None 或空表示全新导入）
        key_cols: 分类键列（消费 graphmodel diff_key；在 new_df 缺列时按在场键列，
            全缺则整批按新增计）

    Returns:
        {"added": n, "updated": n, "skipped": n}
    """
    counts = dict.fromkeys(REPORT_CHANGE_KEYS, 0)
    for category in row_categories(new_df, existing_df, key_cols):
        counts[category] += 1
    return counts


def row_categories(
    new_df: pd.DataFrame,
    existing_df: pd.DataFrame | None,
    key_cols: list[str],
) -> list[str]:
    """classify_rows 的行级形态（逐行分类，输入行序）：added / updated / skipped。

    计数与行级归属同源（单一实现）；`deleted` 由 A5 的删除语义产生，本步恒不出现。
    """
    if new_df is None or new_df.empty:
        return []
    keys = [c for c in key_cols if c in new_df.columns]
    if not keys or existing_df is None or existing_df.empty:
        return ["added"] * len(new_df)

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
    与 rows 等长。四分类视图（added/updated/skipped/deleted）由此派生。
    """

    entity: str
    rows: pd.DataFrame
    categories: tuple[str, ...]

    def counts(self) -> dict[str, int]:
        counts = dict.fromkeys(CHANGE_KEYS, 0)
        for category in self.categories:
            counts[category] += 1
        return counts

    def rows_of(self, category: str) -> pd.DataFrame:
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
        """import-report.json 的 `changes` 结构（三键口径，不含 deleted）。"""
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

    def take_changes(self) -> dict[str, dict]:
        """取走并清零增量累计，返回报告用 changes 结构（三键，含 totals）。"""
        changes: dict[str, dict] = {
            "nodes": {},
            "edges": {},
            "totals": dict.fromkeys(REPORT_CHANGE_KEYS, 0),
        }
        rows = self._conn.execute(
            "SELECT kind, entity, category, count FROM pending_changes ORDER BY rowid"
        ).fetchall()
        self._conn.execute("DELETE FROM pending_changes")
        self._conn.commit()
        for kind, entity, category, count in rows:
            if category not in REPORT_CHANGE_KEYS:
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

        Args:
            frames: {实体名: DataFrame}（节点 df 带 node_id 列；边 df 为规范端点列）
        """
        nodes: dict[str, EntityChanges] = {}
        edges: dict[str, EntityChanges] = {}
        for entity, new_df in frames.items():
            kind = entity_kind(entity)
            rows = new_df.reset_index(drop=True)
            categories = row_categories(
                rows,
                self._existing_frame(kind, entity),
                classify_key_cols(kind, entity),
            )
            entity_changes = EntityChanges(
                entity=entity, rows=rows, categories=tuple(categories)
            )
            (nodes if kind == "nodes" else edges)[entity] = entity_changes
        return ChangeSet(nodes=nodes, edges=edges)

    def apply(self, changeset: ChangeSet, *, record_changes: bool = True) -> None:
        """落库：按输入行序 upsert（命中即删旧插新=行移动到末尾，与 merge 同序）、
        更新列序、累计增量计数。

        skipped 行同样重放（merge 的 drop_duplicates(keep="last") 把输入行整批
        移到末尾，与分类结果无关）；deleted 桶 A4 恒空，不落删除行为。
        """
        for kind, group in (("nodes", changeset.nodes), ("edges", changeset.edges)):
            for entity_changes in group.values():
                self._upsert(kind, entity_changes.entity, entity_changes.rows)
                if record_changes:
                    self._record_pending(kind, entity_changes)
        self._conn.commit()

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
            identity = node_spec(entity).business_key
            for _, row in rows.iterrows():
                key = _cell(row[identity]) if identity in rows.columns else ""
                if not key:
                    key = _cell(row["node_id"]) if "node_id" in rows.columns else ""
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
                key = json.dumps(
                    [_cell(row[c]) if c in row.index else "" for c in dedup_cols],
                    ensure_ascii=False,
                )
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
