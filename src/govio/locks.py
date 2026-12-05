"""进程级 advisory 锁（跨平台）

并发契约（docs/plans/2026-12-05-concurrency-locking-design.md L1）：

- Windows: ``msvcrt.locking``；POSIX: ``fcntl.flock`` —— 进程死亡由内核自动
  释放，**零 stale lock 清理逻辑**（pid 文件租约仅守护进程场景才需要）；
- 锁文件内容记录持有者（pid / hostname / 持有开始时间），冲突消息可指出
  "谁在写"（LibreDB 范式）；
- 等待策略：默认 30s 指数退避 + jitter；``fail_fast=True`` 立即失败（CI 推荐）。
"""

from __future__ import annotations

import contextlib
import os
import random
import socket
import time
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Self

from .errors import GovioLockError

DEFAULT_LOCK_TIMEOUT = 30.0

_BASE_BACKOFF = 0.05
_MAX_BACKOFF = 2.0

# Windows 字节锁会拒绝其它句柄对锁定区间的读写，故锁字节放在高位偏移，
# 持有者信息写在前段（冲突时可被其他进程读取用于诊断）
_LOCK_OFFSET = 4096


class FileLock:
    """跨平台进程级文件锁

    Args:
        lock_path: 锁文件路径（随写入目标放置，如 ``<db>.lock``）
    """

    def __init__(self, lock_path: str | Path) -> None:
        self.lock_path = Path(lock_path)
        self._fh: IO[str] | None = None

    def _try_lock(self, fh: IO[str]) -> bool:
        """非阻塞尝试加锁；成功返回 True"""
        fh.seek(_LOCK_OFFSET)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return False
        return True

    def _write_holder(self, fh: IO[str]) -> None:
        """写入持有者身份（pid / hostname / 开始时间）"""
        fh.seek(0)
        fh.truncate()
        fh.write(
            "govio-lock\n"
            f"{os.getpid()}\n"
            f"{socket.gethostname()}\n"
            f"{datetime.now(UTC).isoformat()}\n"
        )
        fh.flush()

    def _conflict_message(self) -> str:
        """冲突消息：附持有者身份与处理指引"""
        holder = ""
        try:
            lines = self.lock_path.read_text(encoding="utf-8").strip().splitlines()
            if len(lines) >= 4 and lines[0] == "govio-lock":
                holder = f"（持有者: pid={lines[1]} host={lines[2]} 自 {lines[3]}）"
        except OSError:
            pass
        return (
            f"获取写锁超时: {self.lock_path} {holder}\n"
            "处理: 稍后重试；或确认无其他 govio-cli 写入进程（如 meta graph）后重试。"
        )

    def acquire(
        self,
        *,
        timeout: float = DEFAULT_LOCK_TIMEOUT,
        fail_fast: bool = False,
    ) -> None:
        """获取独占锁

        Args:
            timeout: 最长等待秒数（<=0 等价 fail_fast）
            fail_fast: 锁被占用时立即失败

        Raises:
            GovioLockError: 超时或 fail_fast 下锁被占用
        """
        deadline = time.monotonic() + timeout
        delay = _BASE_BACKOFF
        while True:
            fh = open(self.lock_path, "a+", encoding="utf-8")  # noqa: SIM115 - 句柄随锁持有
            if self._try_lock(fh):
                self._fh = fh
                self._write_holder(fh)
                return
            fh.close()
            if fail_fast or timeout <= 0 or time.monotonic() >= deadline:
                raise GovioLockError(self._conflict_message())
            time.sleep(min(delay, _MAX_BACKOFF) * (0.5 + random.random()))  # noqa: S311 - 退避抖动非加密用途
            delay *= 2

    def release(self) -> None:
        """释放锁（幂等）"""
        if self._fh is None:
            return
        with contextlib.suppress(OSError):
            self._fh.seek(_LOCK_OFFSET)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(self._fh.fileno(), msvcrt.LK_UNLCK, 1)
        self._fh.close()
        self._fh = None

    def __enter__(self) -> Self:
        self.acquire()
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()


@contextlib.contextmanager
def advisory_lock(
    lock_path: str | Path,
    *,
    timeout: float = DEFAULT_LOCK_TIMEOUT,
    fail_fast: bool = False,
) -> Iterator[FileLock]:
    """advisory 锁上下文管理器

    Args:
        lock_path: 锁文件路径
        timeout: 最长等待秒数
        fail_fast: 锁被占用时立即失败

    Yields:
        FileLock: 已持锁的锁对象
    """
    lock = FileLock(lock_path)
    lock.acquire(timeout=timeout, fail_fast=fail_fast)
    try:
        yield lock
    finally:
        lock.release()
