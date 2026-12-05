"""写者串行化与崩溃安全写测试（docs/plans/2026-12-05-concurrency-locking-design.md L1）

覆盖：
- FileLock 互斥、fail-fast、超时、释放后可重入
- 锁文件持有者身份（pid）可读
- ObserveStore manifest 并行更新无丢更新（载-改-存持锁）
- manifest / parquet 原子写（temp 文件无残留）
"""

import threading

import pandas as pd
import pytest

from govio.errors import GovioLockError
from govio.fsutil import atomic_replace
from govio.locks import FileLock, advisory_lock
from govio.observe_data.core.observe_store import (
    MANIFEST_FILE,
    MANIFEST_LOCK_FILE,
    Manifest,
    ObserveStore,
)


def test_filelock_mutual_exclusion(tmp_path):
    lock_path = tmp_path / "x.lock"
    lock_a = FileLock(lock_path)
    lock_a.acquire()
    try:
        lock_b = FileLock(lock_path)
        with pytest.raises(GovioLockError, match="获取写锁超时"):
            lock_b.acquire(timeout=0.2)
    finally:
        lock_a.release()
    # 释放后可获取
    lock_b.acquire(timeout=0.2)
    lock_b.release()


def test_filelock_fail_fast_immediate(tmp_path):
    lock_path = tmp_path / "x.lock"
    lock_a = FileLock(lock_path)
    lock_a.acquire()
    try:
        lock_b = FileLock(lock_path)
        with pytest.raises(GovioLockError):
            lock_b.acquire(fail_fast=True)
    finally:
        lock_a.release()


def test_filelock_holder_identity(tmp_path):
    import os

    lock_path = tmp_path / "x.lock"
    lock_a = FileLock(lock_path)
    lock_a.acquire()
    try:
        content = lock_path.read_text(encoding="utf-8")
        assert content.splitlines()[0] == "govio-lock"
        assert str(os.getpid()) in content
        lock_b = FileLock(lock_path)
        with pytest.raises(GovioLockError, match="pid="):
            lock_b.acquire(timeout=0.1)
    finally:
        lock_a.release()


def test_advisory_lock_context_manager(tmp_path):
    lock_path = tmp_path / "x.lock"
    with advisory_lock(lock_path):
        other = FileLock(lock_path)
        with pytest.raises(GovioLockError):
            other.acquire(fail_fast=True)
    with advisory_lock(lock_path, timeout=0.2):
        pass  # 退出后可重入


def test_manifest_save_atomic_no_leftover(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    manifest = Manifest()
    manifest.save()
    assert MANIFEST_FILE.exists()
    leftovers = list(MANIFEST_FILE.parent.glob(".manifest-*.tmp"))
    assert leftovers == []


def test_observe_store_parallel_stores_no_lost_update(tmp_path, monkeypatch):
    """N 线程并发 store：manifest 条目数 = N（计数守恒，无丢更新）"""
    monkeypatch.chdir(tmp_path)
    n = 8
    store = ObserveStore()
    errors: list[Exception] = []

    def worker(i: int) -> None:
        try:
            local = ObserveStore()
            df = pd.DataFrame({"x": [i]})
            local.store(f"df_{i}", df, "ds", f"SELECT {i}")
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    final = Manifest.load()
    assert len(final.dataframes) == n
    assert store.exists("df_0") is False  # 老缓存未刷新不 影响落盘一致性
    assert ObserveStore().exists("df_0") is True


def test_observe_store_release_idempotent(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store = ObserveStore()
    store.store("df_a", pd.DataFrame({"x": [1]}), "ds", "SELECT 1")
    assert store.release("df_a") is True
    assert store.release("df_a") is False
    assert MANIFEST_LOCK_FILE.exists()  # 锁文件留存（文档化最后持有者）


def test_manifest_reload_after_concurrent_write(tmp_path, monkeypatch):
    """写后读：同进程内另一 ObserveStore 实例立即可见"""
    monkeypatch.chdir(tmp_path)
    ObserveStore().store("df_x", pd.DataFrame({"x": [1]}), "ds", "SELECT 1")
    assert ObserveStore().exists("df_x") is True


def test_atomic_replace_retries_windows_handle_race(tmp_path, monkeypatch):
    """Windows 句柄竞争（读侧瞬时打开）下 os.replace 退避重试成功"""
    import govio.fsutil as fsutil

    src = tmp_path / "a.tmp"
    dst = tmp_path / "b.txt"
    src.write_text("new", encoding="utf-8")
    dst.write_text("old", encoding="utf-8")

    real_replace = fsutil.os.replace
    failures = {"n": 3}

    def flaky_replace(a, b):
        if failures["n"] > 0:
            failures["n"] -= 1
            raise PermissionError("WinError 5")
        return real_replace(a, b)

    monkeypatch.setattr(fsutil.os, "replace", flaky_replace)
    atomic_replace(src, dst)
    assert dst.read_text(encoding="utf-8") == "new"


def test_atomic_replace_raises_after_exhaustion(tmp_path, monkeypatch):
    """重试耗尽仍失败（如真权限问题）：原样抛出"""
    import govio.fsutil as fsutil

    src = tmp_path / "a.tmp"
    dst = tmp_path / "b.txt"
    src.write_text("new", encoding="utf-8")

    def always_denied(a, b):
        raise PermissionError("真正的权限问题")

    monkeypatch.setattr(fsutil.os, "replace", always_denied)
    with pytest.raises(PermissionError):
        atomic_replace(src, dst, attempts=3, interval=0.001)
