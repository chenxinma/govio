"""非法 Cypher 错误文本清洗单点（Ladybug / FalkorDB 共用）

图层把执行异常统一包装为 ``ValueError("Generated Cypher Statement is not valid\\n{e}")``
（``graph/ladybug_graph.py``、``graph/falkordb_graph.py``）。原始文本对 CLI 不友好：
包裹行、Cypher 回显、``^^^^`` 指示符与 100+ token 的期望列表会把真正的错误埋掉。
本模块只做「原始文本 → 单行原因 + 可操作提示」的归一：

- 原因保留错误类别前缀（``Parser exception:`` / ``Binder exception:``）与 offset；
- 原因永不含 ``Traceback`` / ``File "`` / ``During handling of the above exception``
  /``Generated Cypher Statement is not valid`` 等噪声行，长度 ≤ ``MAX_REASON_CHARS``；
- 提示按关键字分类（保留字撞名 / 标签或边类型不存在 / 其它），匹配不上就降级为
  通用提示，不引入图库解析依赖，也不吞掉原因本身。

不做 Cypher 校验或自动改写（round11 Q3 nonGoals）；图库文案随版本漂移只影响提示
命中，不影响原因提取。
"""

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Final

WRAPPER_TEXT: Final = "Generated Cypher Statement is not valid"

# 原因单行长度上限：期望列表超长期望列表会刷屏，超出部分截断为 …
MAX_REASON_CHARS: Final = 300

# 期望列表保留的 token 个数（超出部分折叠为 …）
_EXPECTING_KEEP: Final = 6

_EMPTY_REASON: Final = "未知错误（原始异常无可用信息）"

_GENERIC_HINT: Final = (
    "检查 MATCH/RETURN 子句与括号、引号是否配对；设 GOVIO_DEBUG=1 可看完整原始错误"
)

# 噪声行前缀：异常链文字、栈帧、图层的统一包裹行
_NOISE_PREFIXES: Final = (
    WRAPPER_TEXT,
    "Traceback (most recent call last)",
    'File "',
    "During handling of the above exception",
    "The above exception was the direct cause",
)

# ^^^ / ~~~ 指示符行（strip 后只剩标记字符）
_CARET_CHARS: Final = frozenset("^~")

_EXPECTING_RE: Final = re.compile(r"expecting \{([^}]*)\}")
_OFFSET_RE: Final = re.compile(r"offset:?\s*(\d+)")
_OFFSET_SUFFIX_RE: Final = re.compile(r"\((?:line:\s*\d+,\s*)?offset:\s*\d+\)")
# 保留字撞名：Ladybug `mismatched input 'desc' expecting {...}`
_RESERVED_INPUT_RE: Final = re.compile(r"mismatched input '([^']+)'")
# 不存在的标签/边类型：Ladybug `Binder exception: Table RELATES_TO does not exist`
_MISSING_TABLE_RE: Final = re.compile(r"Table\s+(\S+?)\s+does not exist")


def _is_noise(line: str) -> bool:
    """判断已 strip 的单行是否为噪声（包裹行 / 栈帧 / 指示符）"""
    if line.startswith(_NOISE_PREFIXES):
        return True
    return "^" in line and set(line) <= _CARET_CHARS


def _meaningful_lines(raw: str) -> list[str]:
    """剔除噪声后保留有信息量的行，保持原始顺序"""
    return [
        stripped
        for line in raw.splitlines()
        if (stripped := line.strip()) and not _is_noise(stripped)
    ]


def _with_offset(reason: str, extra: Sequence[str]) -> str:
    """原因行本身无 offset 时，从后续行补上（保留出错位置）"""
    if _OFFSET_RE.search(reason):
        return reason
    for line in extra:
        if m := _OFFSET_RE.search(line):
            return f"{reason} (offset: {m.group(1)})"
    return reason


def _shrink_expecting(reason: str) -> str:
    """折叠超长期望列表：保留前 _EXPECTING_KEEP 个 token，其余合为 …"""
    m = _EXPECTING_RE.search(reason)
    if not m:
        return reason
    tokens = [t.strip() for t in m.group(1).split(",") if t.strip()]
    if len(tokens) <= _EXPECTING_KEEP:
        return reason
    kept = ", ".join(tokens[:_EXPECTING_KEEP])
    return f"{reason[: m.start()]}expecting {{{kept}, …}}{reason[m.end() :]}"


def _truncate(reason: str) -> str:
    """截断超长原因，但保住行尾的 offset 后缀"""
    if len(reason) <= MAX_REASON_CHARS:
        return reason
    suffix = m.group(0) if (m := _OFFSET_SUFFIX_RE.search(reason)) else ""
    budget = MAX_REASON_CHARS - len(suffix) - 3  # 预留 " … "
    head = reason[:budget].rstrip(" ,;:")
    return f"{head} … {suffix}" if suffix else f"{head}…"


def _reserved_word_hint(word: str) -> str:
    return (
        f"“{word}” 可能是 Cypher/SQL 保留字（与语句关键字撞名）：换个别名"
        f"（如 AS order_{word}），或用反引号包裹（AS `{word}`）"
    )


def _missing_entity_hint(name: str, schema_path: Path | None) -> str:
    hint = (
        f"节点标签/边类型 “{name}” 在图中不存在：用 MATCH (n) RETURN DISTINCT label(n) "
        "查可用节点标签，用 MATCH ()-[r]->() RETURN DISTINCT type(r) 查可用边类型"
    )
    if schema_path is not None and schema_path.exists():
        hint += f"；也可读 {schema_path.as_posix()}（图模式与标签清单）"
    return hint


def _hint_for(raw: str, schema_path: Path | None) -> str:
    """按原始文本做宽容的关键字分类；匹配不上走通用提示"""
    if m := _RESERVED_INPUT_RE.search(raw):
        return _reserved_word_hint(m.group(1))
    if m := _MISSING_TABLE_RE.search(raw):
        return _missing_entity_hint(m.group(1).rstrip(".:"), schema_path)
    return _GENERIC_HINT


def describe_cypher_error(
    exc: BaseException | str, *, schema_path: Path | None = None
) -> tuple[str, str | None]:
    """把非法 Cypher 异常归一为 (单行原因, 可操作提示)

    Args:
        exc: 异常对象或其原始消息文本（图层包装：``ValueError("Generated ...\\n<内层>")``）
        schema_path: 图模式文件路径（assets 的 schema.md）。存在且命中「标签/边类型
            不存在」时额外指向它；路径是否可达由调用方按运行目录决定

    Returns:
        tuple[str, str | None]: (原因, 提示)。原因恒为单行非空文本，不含栈帧与包裹行；
        提示为单行可操作建议，无建议时为 None
    """
    raw = exc if isinstance(exc, str) else str(exc)
    lines = _meaningful_lines(raw)
    return _build_reason(lines), _hint_for(raw, schema_path)


def _build_reason(lines: Sequence[str]) -> str:
    """取首个有信息量的行作为原因（补 offset → 折叠期望列表 → 截断）"""
    if not lines:
        return _EMPTY_REASON
    return _truncate(_shrink_expecting(_with_offset(lines[0], lines[1:])))
