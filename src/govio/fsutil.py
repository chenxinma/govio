"""文件原子替换（Windows 兼容重试）

Windows 下 `os.replace` 无法替换被其他句柄**短暂打开**的目标文件
（Python `open()` 不带 `FILE_SHARE_DELETE`）：并发读者读取小文件
（CURRENT 指针 / manifest / config）的瞬间会让替换抛 `PermissionError`。
目标文件小、读者持句柄窗口极短，退避重试即可覆盖；重试耗尽仍失败
则原样抛出（如真正的权限问题）。

POSIX 下 `os.replace` 无此限制，重试循环不会触发。
"""

from __future__ import annotations

import os
import time
from pathlib import Path

_REPLACE_ATTEMPTS = 100
_REPLACE_INTERVAL = 0.02


def atomic_replace(
    src: str | Path,
    dst: str | Path,
    *,
    attempts: int = _REPLACE_ATTEMPTS,
    interval: float = _REPLACE_INTERVAL,
) -> None:
    """原子替换目标文件，Windows 句柄竞争下退避重试

    Args:
        src: 临时文件（已完整写入）
        dst: 目标路径
        attempts: 最大尝试次数
        interval: 重试间隔（秒）

    Raises:
        PermissionError: 重试耗尽仍无法替换
    """
    src_str, dst_str = str(src), str(dst)
    for i in range(attempts):
        try:
            os.replace(src_str, dst_str)
        except PermissionError:
            if i == attempts - 1:
                raise
            time.sleep(interval)
        else:
            return


def read_text_with_retry(
    path: str | Path,
    *,
    encoding: str = "utf-8",
    attempts: int = _REPLACE_ATTEMPTS,
    interval: float = _REPLACE_INTERVAL,
) -> str:
    """读取小文本文件，与并发原子替换撞车时退避重试

    读侧同样会撞上替换瞬间（Windows 下目标名被替换操作短暂锁定，
    open 抛 PermissionError）；窗口极短，退避重试即可。

    Args:
        path: 文件路径
        encoding: 编码
        attempts: 最大尝试次数
        interval: 重试间隔（秒）

    Returns:
        str: 文件内容

    Raises:
        PermissionError: 重试耗尽仍无法读取
        FileNotFoundError: 文件不存在（不重试）
    """
    for i in range(attempts):
        try:
            return Path(path).read_text(encoding=encoding)
        except PermissionError:
            if i == attempts - 1:
                raise
            time.sleep(interval)
    raise AssertionError("unreachable")
