"""Ladybug 图库代际管理（copy-on-write + CURRENT 指针）

并发契约（docs/plans/2026-12-05-concurrency-locking-design.md L1'）：

Ladybug 的 RO 读者与 RW 写者不可共存（引擎语义，跨进程同样受限），
长写入（`meta graph`）通过写**新代文件** + **原子切换 CURRENT 指针**实现
copy-on-write：读者任意时刻见到完整旧版或完整新版，写锁窗口缩到一次
小文件替换。规避了 Windows 下 `os.replace` 无法替换被打开的大文件的限制。

布局（以 `ontology.lbdb` 为例）：

- ``ontology.lbdb``：无指针时的直连库（兼容旧部署）
- ``ontology.lbdb.gen1``、``.gen2``…：代际库文件
- ``ontology.lbdb.CURRENT``：文本指针（内容为当前代文件名），原子替换

GC：保留当前代 + 上一代（回滚用），更早的代延迟删除（Windows 上被读者
打开的文件删除失败则留待下次 GC）。
"""

from __future__ import annotations

import contextlib
import os
import shutil
import tempfile
from pathlib import Path

from govio.fsutil import atomic_replace, read_text_with_retry

CURRENT_SUFFIX = ".CURRENT"
GEN_INFIX = ".gen"
_KEEP_GENERATIONS = 2


def current_pointer_path(db_path: str | Path) -> Path:
    """CURRENT 指针文件路径"""
    return Path(f"{db_path}{CURRENT_SUFFIX}")


def resolve_db_path(db_path: str | Path) -> Path:
    """解析实际打开的库文件

    存在 CURRENT 指针则返回当前代文件；否则返回原路径（直连模式）。

    Args:
        db_path: 配置的库文件路径

    Returns:
        Path: 实际应打开的库文件路径
    """
    pointer = current_pointer_path(db_path)
    if pointer.exists():
        try:
            name = read_text_with_retry(pointer).strip()
        except PermissionError:
            # 重试耗尽（替换竞争极长尾）：退回原路径不阻断读取
            return Path(db_path)
        if name:
            gen = Path(name)
            return gen if gen.is_absolute() else pointer.parent / gen
    return Path(db_path)


def next_gen_path(db_path: str | Path) -> Path:
    """分配新代文件路径（``<db>.gen<N>``，N 单调递增且不与现存冲突）"""
    base = Path(db_path)
    prefix = base.name + GEN_INFIX
    n = 0
    for p in base.parent.glob(prefix + "*"):
        suffix = p.name[len(prefix) :]
        if suffix.isdigit():
            n = max(n, int(suffix))
    return base.parent / f"{prefix}{n + 1}"


def materialize_new_gen(db_path: str | Path, *, copy_current: bool) -> Path:
    """生成新代文件

    copy_current=True（增量 upsert）时复制当前代作为基底，包含
    ``.wal`` 侧文件（若有，保证未 checkpoint 的事务不丢）；
    copy_current=False（全量重建）时仅分配新代路径，由导入创建。

    Args:
        db_path: 配置的库文件路径
        copy_current: 是否复制当前代

    Returns:
        Path: 新代库文件路径（copy_current=False 时文件尚未创建）
    """
    current = resolve_db_path(db_path)
    gen = next_gen_path(db_path)
    if copy_current and current.exists():
        shutil.copyfile(current, gen)
        wal = Path(str(current) + ".wal")
        if wal.exists():
            shutil.copyfile(wal, Path(str(gen) + ".wal"))
    return gen


def switch_generation(db_path: str | Path, gen: str | Path) -> None:
    """原子切换 CURRENT 指针到指定代（tempfile + os.replace）"""
    pointer = current_pointer_path(db_path)
    gen_name = Path(gen).name
    fd, tmp_name = tempfile.mkstemp(
        dir=pointer.parent, prefix=".current-", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(gen_name + "\n")
        atomic_replace(tmp_name, pointer)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise


def gc_generations(db_path: str | Path) -> None:
    """清理过旧代际（保留当前代 + 上一代）

    删除失败（如文件被读者打开）静默留待下次 GC；指针存在时顺带清理
    已被取代的直连旧库文件（仅当其非当前代）。
    """
    base = Path(db_path)
    pointer = current_pointer_path(db_path)
    current = resolve_db_path(db_path)

    prefix = base.name + GEN_INFIX
    gens = sorted(
        (p for p in base.parent.glob(prefix + "*") if p.name[len(prefix) :].isdigit()),
        key=lambda p: int(p.name[len(prefix) :]),
    )
    for stale in gens[:-_KEEP_GENERATIONS]:
        with contextlib.suppress(OSError):
            stale.unlink()
            wal = Path(str(stale) + ".wal")
            if wal.exists():
                wal.unlink()

    # 直连旧库已被代际取代时清理
    if pointer.exists() and base.exists() and base.resolve() != current.resolve():
        with contextlib.suppress(OSError):
            base.unlink()


def delete_generations(db_path: str | Path) -> None:
    """删除全部代际与指针（`meta graph delete` / clear 用）"""
    base = Path(db_path)
    pointer = current_pointer_path(db_path)
    prefix = base.name + GEN_INFIX
    for p in base.parent.glob(prefix + "*"):
        with contextlib.suppress(OSError):
            p.unlink()
    with contextlib.suppress(OSError):
        pointer.unlink()
    with contextlib.suppress(OSError):
        base.unlink()
