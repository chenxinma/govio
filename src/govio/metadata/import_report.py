"""导入校验报告（import-report.json）。

`meta graph` / `meta import-schema` 在图库更新成功后生成校验报告：各节点/边类型
导入计数、本次实际写入图的记录数、写图后实测图状态、仓储视角的会话增量、校验项
结果（重复 node_id / 必填缺失 / 孤儿边）。

三段计数口径必须分开读（round11 Q2 口径诚实化，report_version=2）：

- `import_counts`：CSV 目录现状各实体行数（帧取自仓储 `snapshot()`，与
  parse_*_csv(export 产物) 同构）；
- `applied`：本次真正交给图 loader 的行数（取数源是**本轮 `--output` 目录**的 CSV 帧，
  不是仓储快照；`--only` 时只含所选实体；backend=none 时为 null + `applied_reason`）；
- `graph_state`：写图后对图后端实测的类型计数（`available`/`reason`），
  后端不可查时 null + reason，不抛异常、不改退出码；
- `changes`：**仓储视角的本会话增量**（`take_changes()` 取走清零），新增=业务键
  不存在、更新=键存在但值变、跳过=值与上次同（`skipped` ≠ 未写入图——本轮仍
  交给了图 loader，见 `applied`）。

`import-delta.json` 机制随仓储化退役。手工/旧产物目录先经 `adopt_csv_dir`
收编再出报告。
"""

import json
from collections import Counter
from collections.abc import Collection, Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

from ..graphmodel import (
    ParsedEdgeCsv,
    ParsedNodeCsv,
    edge_csv_files,
    node_csv_files,
    parse_edge_csv,
    parse_node_csv,
    required_attrs,
)
from .repository import REPORT_CHANGE_KEYS

REPORT_FILE = "import-report.json"
REPORT_VERSION = 2

# 每项校验最多列出的样例条数
MAX_EXAMPLES = 5

# backend=none（不写图）时 applied 段为 null，原因落 applied_reason
APPLIED_REASON_NO_BACKEND = "未配置 graph backend（backend=none），本次未向图写入"

# 未执行图状态查询（调用方没传 graph_state 段）时的占位原因
GRAPH_STATE_REASON_NOT_QUERIED = "未执行图状态查询（未传入 graph_state 段）"


def _empty_changes() -> dict[str, dict]:
    return {
        "nodes": {},
        "edges": {},
        "totals": dict.fromkeys(REPORT_CHANGE_KEYS, 0),
    }


# ---------------------------------------------------------------------------
# 报告内容：导入计数 + 校验项（帧为数据源：仓储 snapshot 或 read_csv_dir）
# ---------------------------------------------------------------------------


def collect_import_counts(
    frames: Mapping[str, ParsedNodeCsv | ParsedEdgeCsv],
) -> dict[str, dict[str, int]]:
    """各节点/边类型的导入行数（只统计固定文件名对应的已解析帧）。"""
    counts: dict[str, dict[str, int]] = {"nodes": {}, "edges": {}}
    for filename, label in node_csv_files().items():
        parsed = frames.get(filename)
        if parsed is None:
            continue
        counts["nodes"][label] = len(parsed.df)
    for filename, edge_type in edge_csv_files().items():
        parsed = frames.get(filename)
        if parsed is None:
            continue
        counts["edges"][edge_type] = len(parsed.df)
    return counts


def collect_applied_counts(
    frames: Mapping[str, ParsedNodeCsv | ParsedEdgeCsv],
    only: Collection[str] | None = None,
) -> dict[str, Any]:
    """本轮交给图 loader 的行数（按实体名）：`{nodes, edges, totals}`。

    帧即 loader 读到的 CSV 行（`read_applied_frames(csv_dir)` 的结果），区别只在
    `only` 非空时只统计所选实体（`meta graph --only` 的部分刷写）。

    Args:
        frames: `read_applied_frames(csv_dir)` 的结果（本轮 `--output` 目录的帧）
        only: 只统计的实体名（CSV 文件对应的节点标签/边类型）；None = 全量
    """
    selected = None if only is None else set(only)
    counts: dict[str, Any] = {"nodes": {}, "edges": {}, "totals": 0}
    for filename, label in node_csv_files().items():
        parsed = frames.get(filename)
        if parsed is None or (selected is not None and label not in selected):
            continue
        counts["nodes"][label] = len(parsed.df)
    for filename, edge_type in edge_csv_files().items():
        parsed = frames.get(filename)
        if parsed is None or (selected is not None and edge_type not in selected):
            continue
        counts["edges"][edge_type] = len(parsed.df)
    counts["totals"] = sum(counts["nodes"].values()) + sum(counts["edges"].values())
    return counts


def read_applied_frames(
    csv_dir: Path,
) -> dict[str, ParsedNodeCsv | ParsedEdgeCsv]:
    """本轮实际交给图 loader 的目录帧（`applied` 的取数源）。

    逐文件按 loader 同口径解析（`parse_node_csv` / `parse_edge_csv`），表头不合约定
    或不可读的文件跳过（loader 侧同样跳过；整体失败时不会走到报告）。**不用仓储
    `snapshot()`**：仓储全局持久且 `adopt_csv_dir` 不清理，共享仓储/多目录时快照会把
    别的目录的实体算进本轮 `applied`（如 dirA 全量后再用只放几条边的 dirB 跑
    `meta graph`，快照仍报 dirA 的全部实体）。

    Args:
        csv_dir: 本轮 `--output` 的 CSV 目录（即传给 loader 的那个目录）
    """
    frames: dict[str, ParsedNodeCsv | ParsedEdgeCsv] = {}
    for filename in node_csv_files():
        path = csv_dir / filename
        if not path.exists():
            continue
        try:
            frames[filename] = parse_node_csv(path)
        except (ValueError, OSError):
            continue
    for filename in edge_csv_files():
        path = csv_dir / filename
        if not path.exists():
            continue
        try:
            frames[filename] = parse_edge_csv(path)
        except (ValueError, OSError):
            continue
    return frames


def run_validation_checks(
    frames: Mapping[str, ParsedNodeCsv | ParsedEdgeCsv],
) -> list[dict[str, Any]]:
    """对状态帧执行三项校验：重复 node_id / 必填缺失 / 孤儿边。

    - duplicate_node_ids: 同一节点 CSV 内 `:ID(...)` 值重复
    - missing_required: 节点缺 node_id 或必填属性（必填集由元模型
      `graphmodel.required_attrs` 驱动，属性列存在时检非空，缺列不报）、边缺端点 ID
    - orphan_edges: 边端点 ID 不在任何节点帧中（空端点计入 missing_required）

    Returns:
        每项 {"name", "status": "pass"/"fail", "count", "examples"}（样例最多 MAX_EXAMPLES 条）
    """
    node_ids: set[str] = set()
    duplicate_examples: list[str] = []
    missing_examples: list[str] = []
    orphan_examples: list[str] = []
    duplicate_count = 0
    missing_count = 0
    orphan_count = 0

    for filename, node_type in node_csv_files().items():
        parsed = frames.get(filename)
        if parsed is None:
            continue
        df = parsed.df
        id_col = parsed.id_col
        ids = df[id_col].tolist()
        for nid, cnt in Counter(ids).items():
            if nid and cnt > 1:
                duplicate_count += cnt - 1
                if len(duplicate_examples) < MAX_EXAMPLES:
                    duplicate_examples.append(f"{filename}: {nid} 出现 {cnt} 次")
        node_ids.update(i for i in ids if i)
        required = required_attrs(node_type)
        for row_no, row in enumerate(df.itertuples(index=False, name=None), start=2):
            row_map = dict(zip(df.columns, row, strict=True))
            problems = []
            if not str(row_map[id_col]).strip():
                problems.append(f"{id_col} 为空")
            for attr in required:
                if attr in df.columns and not str(row_map[attr]).strip():
                    problems.append(f"{attr} 为空")
            if problems:
                missing_count += 1
                if len(missing_examples) < MAX_EXAMPLES:
                    missing_examples.append(
                        f"{filename} 第{row_no}行: {'，'.join(problems)}"
                    )

    for filename in edge_csv_files():
        parsed = frames.get(filename)
        if parsed is None:
            continue
        df = parsed.df
        src_col, dst_col = parsed.start_col, parsed.end_col
        for row_no, (src_raw, dst_raw) in enumerate(
            zip(df[src_col], df[dst_col], strict=True), start=2
        ):
            src, dst = str(src_raw).strip(), str(dst_raw).strip()
            if not src or not dst:
                missing_count += 1
                if len(missing_examples) < MAX_EXAMPLES:
                    missing_examples.append(f"{filename} 第{row_no}行: 边端点 ID 为空")
                continue
            if src not in node_ids or dst not in node_ids:
                orphan_count += 1
                if len(orphan_examples) < MAX_EXAMPLES:
                    orphan_examples.append(f"{filename}: {src} -> {dst} 缺少端点节点")

    def result(name: str, count: int, examples: list[str]) -> dict[str, Any]:
        return {
            "name": name,
            "status": "fail" if count else "pass",
            "count": count,
            "examples": examples,
        }

    return [
        result("duplicate_node_ids", duplicate_count, duplicate_examples),
        result("missing_required", missing_count, missing_examples),
        result("orphan_edges", orphan_count, orphan_examples),
    ]


def build_import_report(
    frames: Mapping[str, ParsedNodeCsv | ParsedEdgeCsv],
    csv_dir: Path,
    mode: str,
    backend: str,
    changes: dict[str, dict] | None = None,
    *,
    applied: dict[str, Any] | None = None,
    graph_state: dict[str, Any] | None = None,
    only: Collection[str] | None = None,
) -> dict[str, Any]:
    """组装校验报告字典（不落盘）。

    Args:
        frames: 状态帧（`MetadataRepository.snapshot()` 或 `read_csv_dir` 的结果）
        csv_dir: 导入任务的 CSV 目录（写入报告 csv_dir 字段）
        mode: graph 更新模式（update / rebuild）
        backend: 图后端名（falkordb / ladybug / none）
        changes: `MetadataRepository.take_changes()` 的结果；缺省按零值处理
        applied: 本次交给图 loader 的行数（`collect_applied_counts` 形状）；
            缺省由 `csv_dir` 现读现算（`read_applied_frames(csv_dir)`，即本轮真正交给
            loader 的目录），**不用 `frames` 的仓储快照**（共享仓储/多目录时会虚报）；
            backend=none 时忽略并置 null
        graph_state: 写图后实测图状态段（`govio.graph.graph_state` 生成）；
            缺省为 `available: false` + 未查询原因
        only: `--only` 所选实体名（只影响 applied 的行数统计范围）

    Returns:
        报告字典，结构见 docs/specs/cli.md「校验报告」
    """
    if changes is None:
        changes = _empty_changes()
    applied_section = None
    applied_reason = APPLIED_REASON_NO_BACKEND if backend == "none" else None
    if backend != "none":
        counts = (
            applied
            if applied is not None
            else collect_applied_counts(read_applied_frames(csv_dir), only)
        )
        applied_section = {"mode": mode, **counts}
    if graph_state is None:
        graph_state = {
            "available": False,
            "queried_at": None,
            "nodes": None,
            "edges": None,
            "reason": GRAPH_STATE_REASON_NOT_QUERIED,
        }
    checks = run_validation_checks(frames)
    failed = sum(1 for c in checks if c["status"] != "pass")
    return {
        "report_version": REPORT_VERSION,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "csv_dir": str(csv_dir),
        "mode": mode,
        "backend": backend,
        "import_counts": collect_import_counts(frames),
        "applied": applied_section,
        "applied_reason": applied_reason,
        "graph_state": graph_state,
        "changes": changes,
        "checks": checks,
        "summary": {
            "status": "fail" if failed else "pass",
            "checks_total": len(checks),
            "checks_failed": failed,
            "changes_totals": dict(changes["totals"]),
            "applied_totals": applied_section["totals"] if applied_section else None,
        },
    }


def write_import_report(report: dict[str, Any], path: Path) -> Path:
    """整体序列化后单次写入，失败时不留半截报告。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
