"""非法 Cypher 错误文本清洗单点（Ladybug / FalkorDB 共用）

图层把执行异常统一包装为 ``ValueError("Generated Cypher Statement is not valid\\n{e}")``
（``graph/ladybug_graph.py``、``graph/falkordb_graph.py``）。原始文本对 CLI 不友好：
包裹行、Cypher 回显、``^^^^``/``~~~`` 指示符与 100+ token 的期望列表会把真正的错误埋掉。
本模块只做「原始文本 → 单行原因 + 可操作提示」的归一：

- 原因保留错误类别前缀（``Parser exception:`` / ``Binder exception:``）与位置
  （``(line: L, offset: N)``）；
- 原因永不含 ``Traceback`` / ``File "`` / ``During handling of the above exception``
  /``Generated Cypher Statement is not valid`` 等噪声行，长度 ≤ ``MAX_REASON_CHARS``；
- 提示按关键字分类（保留字撞名 / 标签或边类型不存在 / 属性名不存在 / 其它），
  匹配不上就降级为通用提示，不引入图库解析依赖，也不吞掉原因本身。

提示里的探针句按后端方言分支（本机 Ladybug 0.19 实测：``label(n)`` / ``label(r)``
可用，``type(r)`` 报 ``Catalog exception: function TYPE does not exist``；FalkorDB
侧按 ``falkordb_graph.py`` 的参考实现用 ``labels(n)`` / ``type(r)``）。后端未知
（``backend=None``）时只给后端无关的措辞，不给可能报错的 Cypher。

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

# 提示里指向的图模式文件默认位置（与 cli/query.SCHEMA_HINT_PATH 同一默认值，
# 该默认值的单点在此，CLI 侧直接复用，避免两处各写一份路径）
DEFAULT_SCHEMA_PATH: Final = Path(".agents/skills/govio/assets/schema.md")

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

# Cypher 回显行：Ladybug 会把出错的语句整行加引号回显（"MATCH ..."）
_ECHO_LINE_RE: Final = re.compile(r'^".*"$')

_EXPECTING_RE: Final = re.compile(r"expecting \{([^}]*)\}")
_LINE_RE: Final = re.compile(r"line:\s*(\d+)")
_OFFSET_RE: Final = re.compile(r"offset:?\s*(\d+)")
_OFFSET_SUFFIX_RE: Final = re.compile(r"\((?:line:\s*\d+,\s*)?offset:\s*\d+\)")
# 保留字撞名：Ladybug `mismatched input 'desc' expecting {...}`
_RESERVED_INPUT_RE: Final = re.compile(r"mismatched input '([^']+)'")
# 不存在的标签/边类型：Ladybug `Binder exception: Table RELATES_TO does not exist`
_MISSING_TABLE_RE: Final = re.compile(r"Table\s+(\S+?)\s+does not exist")
# 不存在的属性：Ladybug `Binder exception: Cannot find property no_such for t`
_MISSING_PROPERTY_RE: Final = re.compile(r"Cannot find property\s+(\S+?)\s+for\s+(\S+)")

# 后端方言：列出节点标签 / 边类型的探针句（Ladybug 与 FalkorDB 的函数名不同）
_PROBE_NODE_LABELS: Final = {
    "ladybug": "MATCH (n) RETURN DISTINCT label(n) AS label",
    "falkordb": "MATCH (n) RETURN DISTINCT labels(n) AS label",
}
_PROBE_EDGE_TYPES: Final = {
    "ladybug": "MATCH ()-[r]->() RETURN DISTINCT label(r) AS type",
    "falkordb": "MATCH ()-[r]->() RETURN DISTINCT type(r) AS type",
}


def _is_noise(line: str) -> bool:
    """判断已 strip 的单行是否为噪声（包裹行 / 栈帧 / 指示符 / Cypher 回显）"""
    if line.startswith(_NOISE_PREFIXES):
        return True
    if line and set(line) <= _CARET_CHARS:
        return True
    return bool(_ECHO_LINE_RE.match(line))


def _meaningful_lines(raw: str) -> list[str]:
    """剔除噪声后保留有信息量的行，保持原始顺序"""
    return [
        stripped
        for line in raw.splitlines()
        if (stripped := line.strip()) and not _is_noise(stripped)
    ]


def _with_offset(reason: str, extra: Sequence[str]) -> str:
    """原因行本身无位置时，从后续行补回（line 与 offset 都保）"""
    if _OFFSET_RE.search(reason):
        return reason
    offset = None
    line_no = None
    for line in extra:
        if m := _OFFSET_RE.search(line):
            offset = m.group(1)
            if line_of := _LINE_RE.search(line):
                line_no = line_of.group(1)
            break
    if offset is None:
        # 只有 line 没有 offset：仍补回行号（与「都没有」区分开）
        line_no = next(
            (m.group(1) for line in extra if (m := _LINE_RE.search(line))), None
        )
        if line_no is None or "(line:" in reason:
            return reason
        return f"{reason} (line: {line_no})"
    if line_no is not None:
        return f"{reason} (line: {line_no}, offset: {offset})"
    return f"{reason} (offset: {offset})"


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


def _schema_pointer(schema_path: Path | None) -> str:
    """提示里指向的图模式文件：运行目录可达则用实际路径，否则用默认 assets 路径"""
    if schema_path is not None and schema_path.exists():
        return schema_path.as_posix()
    return DEFAULT_SCHEMA_PATH.as_posix()


def _reserved_word_hint(word: str) -> str:
    return (
        f"“{word}” 可能是 Cypher/SQL 保留字（与语句关键字撞名）：换个别名"
        f"（如 AS order_{word}），或用反引号包裹（AS `{word}`）"
    )


def _missing_entity_hint(
    name: str, schema_path: Path | None, backend: str | None
) -> str:
    if backend in _PROBE_NODE_LABELS:
        hint = (
            f"节点标签/边类型 “{name}” 在图中不存在：用 {_PROBE_NODE_LABELS[backend]} "
            f"查可用节点标签，用 {_PROBE_EDGE_TYPES[backend]} 查可用边类型"
        )
    else:
        hint = f"节点标签/边类型 “{name}” 在图中不存在：先查图中现有节点标签与边类型"
    return hint + f"；也可读 {_schema_pointer(schema_path)}（图模式与标签清单）"


def _missing_property_hint(
    prop: str, var: str, schema_path: Path | None, backend: str | None
) -> str:
    hint = (
        f"属性名可能拼错：属性 “{prop}”（变量 {var}）在图里不存在；"
        f"查 {_schema_pointer(schema_path)} 的属性清单"
    )
    if backend in _PROBE_NODE_LABELS:
        # Ladybug 0.19 实测 MATCH (n:<Label>) RETURN * LIMIT 1 可用（返回节点 map）
        hint += "，或 MATCH (n:<Label>) RETURN * LIMIT 1 看实际属性名"
    return hint


def _hint_for(raw: str, schema_path: Path | None, backend: str | None) -> str:
    """按原始文本做宽容的关键字分类；匹配不上走通用提示"""
    if m := _RESERVED_INPUT_RE.search(raw):
        word = m.group(1)
        # 非标识符 token（如 ')'、'<EOF>'）不是保留字撞名，别给荒谬的改别名建议
        return _reserved_word_hint(word) if word.isidentifier() else _GENERIC_HINT
    if m := _MISSING_TABLE_RE.search(raw):
        return _missing_entity_hint(m.group(1).rstrip(".:"), schema_path, backend)
    if m := _MISSING_PROPERTY_RE.search(raw):
        return _missing_property_hint(
            m.group(1).rstrip(".:"), m.group(2).rstrip(".:"), schema_path, backend
        )
    return _GENERIC_HINT


def describe_cypher_error(
    exc: BaseException | str,
    *,
    schema_path: Path | None = None,
    backend: str | None = None,
) -> tuple[str, str | None]:
    """把非法 Cypher 异常归一为 (单行原因, 可操作提示)

    Args:
        exc: 异常对象或其原始消息文本（图层包装：``ValueError("Generated ...\\n<内层>")``）
        schema_path: 图模式文件路径（assets 的 schema.md）。存在时提示指向它；
            不可达时退到默认 assets 路径（``DEFAULT_SCHEMA_PATH``）
        backend: 当前图后端（``"ladybug"`` / ``"falkordb"``）。决定提示里的探针句
            方言；``None``（库内直接调用、后端未知）时不给出可能报错的 Cypher

    Returns:
        tuple[str, str | None]: (原因, 提示)。原因恒为单行非空文本，不含栈帧与包裹行；
        提示为单行可操作建议，无建议时为 None
    """
    raw = exc if isinstance(exc, str) else str(exc)
    lines = _meaningful_lines(raw)
    return _build_reason(lines), _hint_for(raw, schema_path, backend)


def _build_reason(lines: Sequence[str]) -> str:
    """取首个有信息量的行作为原因（补位置 → 折叠期望列表 → 截断）"""
    if not lines:
        return _EMPTY_REASON
    return _truncate(_shrink_expecting(_with_offset(lines[0], lines[1:])))
