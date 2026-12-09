"""导入校验报告（import-report.json）。

`meta graph` / `meta import-schema` 在图库更新成功后生成校验报告：各节点/边类型
导入计数、本次新增/更新/跳过数、校验项结果（重复 node_id / 必填缺失 / 孤儿边）。

报告数据源为元数据仓储（round8 A4 仓储化）：`import_counts` 与三项校验取自
`MetadataRepository.snapshot()`（与 parse_*_csv(export 产物) 同构的帧），
`changes` 取自 `take_changes()`（增量累计取走清零）；`import-delta.json`
机制随仓储化退役。手工/旧产物目录先经 `adopt_csv_dir` 收编再出报告。
"""

import json
from collections import Counter
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

from ..graphmodel import (
    ParsedEdgeCsv,
    ParsedNodeCsv,
    edge_csv_files,
    node_csv_files,
    required_attrs,
)
from .repository import REPORT_CHANGE_KEYS

REPORT_FILE = "import-report.json"
REPORT_VERSION = 1

# 每项校验最多列出的样例条数
MAX_EXAMPLES = 5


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
) -> dict[str, Any]:
    """组装校验报告字典（不落盘）。

    Args:
        frames: 状态帧（`MetadataRepository.snapshot()` 或 `read_csv_dir` 的结果）
        csv_dir: 导入任务的 CSV 目录（写入报告 csv_dir 字段）
        mode: graph 更新模式（update / rebuild）
        backend: 图后端名（falkordb / ladybug / none）
        changes: `MetadataRepository.take_changes()` 的结果；缺省按零值处理

    Returns:
        报告字典，结构见 docs/specs/cli.md「校验报告」
    """
    if changes is None:
        changes = _empty_changes()
    checks = run_validation_checks(frames)
    failed = sum(1 for c in checks if c["status"] != "pass")
    return {
        "report_version": REPORT_VERSION,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "csv_dir": str(csv_dir),
        "mode": mode,
        "backend": backend,
        "import_counts": collect_import_counts(frames),
        "changes": changes,
        "checks": checks,
        "summary": {
            "status": "fail" if failed else "pass",
            "checks_total": len(checks),
            "checks_failed": failed,
            "changes_totals": dict(changes["totals"]),
        },
    }


def write_import_report(report: dict[str, Any], path: Path) -> Path:
    """整体序列化后单次写入，失败时不留半截报告。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
