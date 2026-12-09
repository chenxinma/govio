"""崩溃注入验收测试（docs/plans/2026-12-05-concurrency-locking-design.md 验收标准）

以 `kill`（POSIX）/ `TerminateProcess`（Windows，等价 kill -9）强杀持锁/写入
进程，验证：

- 进程死亡后 OS 级锁自动释放（零 stale lock，重启即可获取）
- manifest 崩溃后仍为合法 JSON（tempfile + os.replace 原子写），且可继续写入
- 崩溃后重跑幂等（残半代不切换指针，旧版完整可读）
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pandas as pd

from govio.fsutil import read_text_with_retry
from govio.graph.ladybug_generation import resolve_db_path, switch_generation
from govio.locks import FileLock
from govio.observe_data.core.observe_store import MANIFEST_FILE, ObserveStore

REPO_ROOT = Path(__file__).resolve().parents[1]


def _child_env() -> dict:
    """子进程运行环境：src 入 PYTHONPATH，标准 IO 固定 UTF-8

    不固定编码时 Windows 子进程的 stdout 跟随系统 ANSI 代码页（CI runner 为
    cp1252），loader 的中文进度 print 会在写进程里抛 UnicodeEncodeError 打断
    验收（Linux 侧默认 UTF-8 不受影响）。父进程侧读取管道同样固定 UTF-8
    （subprocess 的 encoding="utf-8"）：text=True 不指定 encoding 时按 locale
    解码，cp1252 下解 UTF-8 中文（如 "重" 含 0x8d）会再抛 UnicodeDecodeError。
    """
    env = os.environ.copy()
    src = str(REPO_ROOT / "src")
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _spawn(code: str, args: list[str], cwd: Path) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, "-c", textwrap.dedent(code), *args],
        cwd=cwd,
        env=_child_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )


_LOCK_HOLDER = """
import sys, time
from govio.locks import FileLock

lock = FileLock(sys.argv[1])
lock.acquire()
print("LOCKED", flush=True)
time.sleep(60)
"""

_MANIFEST_SPAMMER = """
import sys
import pandas as pd
from govio.observe_data.core.observe_store import ObserveStore

store = ObserveStore()
for i in range(10_000):
    store.store(f"df_{i}", pd.DataFrame({"x": [i]}), "ds", f"SELECT {i}")
print("OK")
"""


def _kill(proc: subprocess.Popen) -> None:
    """强杀子进程（POSIX kill -9 / Windows TerminateProcess）"""
    proc.kill()
    proc.wait(timeout=30)


# ---------------------------------------------------------------------------
# 崩溃安全：锁
# ---------------------------------------------------------------------------


def test_crash_releases_lock_immediately(tmp_path):
    """持锁进程被强杀后，锁立即可获取（内核自动释放，无 stale lock）"""
    lock_path = tmp_path / "x.lock"
    proc = _spawn(_LOCK_HOLDER, [str(lock_path)], tmp_path)
    assert proc.stdout is not None
    assert proc.stdout.readline().strip() == "LOCKED"

    _kill(proc)

    lock = FileLock(lock_path)
    lock.acquire(timeout=5)  # 超时即失败；强杀后应立即成功
    lock.release()


def test_crash_then_rerun_succeeds(tmp_path):
    """强杀后重跑持锁脚本（模拟 CLI 重启）：正常获取"""
    lock_path = tmp_path / "x.lock"
    proc = _spawn(_LOCK_HOLDER, [str(lock_path)], tmp_path)
    assert proc.stdout is not None
    proc.stdout.readline()
    _kill(proc)

    result = _spawn(_LOCK_HOLDER, [str(lock_path)], tmp_path)
    assert result.stdout is not None
    assert result.stdout.readline().strip() == "LOCKED"
    _kill(result)


# ---------------------------------------------------------------------------
# 崩溃安全：manifest
# ---------------------------------------------------------------------------


def test_manifest_valid_json_after_kill(tmp_path, monkeypatch):
    """写入循环中被强杀：manifest 仍是合法 JSON，且可继续写入"""
    monkeypatch.chdir(tmp_path)
    proc = _spawn(_MANIFEST_SPAMMER, [], tmp_path)
    # 等子进程真正开始写再击杀：冷启动（导入 pandas 等）可能超过固定等待，
    # 杀在首条写入前会让 manifest 尚不存在，崩溃点根本没被测到。
    deadline = time.monotonic() + 30
    while not MANIFEST_FILE.exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert MANIFEST_FILE.exists(), "子进程 30s 内未写入 manifest"
    time.sleep(0.2)  # 再写若干条后击杀（可处于任意时点）
    _kill(proc)

    # 原子写保证：要么旧要么新，绝无半截 JSON。读取用生产同款 read_text_with_retry：
    # Windows 下被杀进程最后一次 os.replace 后目标名短暂锁定，裸 open 会撞
    # PermissionError（fsutil 契约场景）；本断言检验 JSON 完好，不检验一次 open 必成。
    data = json.loads(read_text_with_retry(MANIFEST_FILE))
    written = len(data["dataframes"])
    assert written < 10_000  # 确认击杀发生在写入中途

    # 崩溃后可继续写入（锁已释放、文件完好）
    store = ObserveStore()
    store.store("after_crash", pd.DataFrame({"x": [0]}), "ds", "SELECT 0")
    assert ObserveStore().exists("after_crash") is True


# ---------------------------------------------------------------------------
# 崩溃安全：代际指针
# ---------------------------------------------------------------------------


def test_unswitched_generation_keeps_old_visible(tmp_path):
    """写入失败/崩溃于切换前：指针不动，旧版完整可读（重跑幂等）"""
    db_path = tmp_path / "ontology.lbdb"
    gen1 = tmp_path / "ontology.lbdb.gen1"
    gen1.write_text("v1-content", encoding="utf-8")
    switch_generation(db_path, gen1)

    # 模拟：新代写到一半崩溃（残半代存在但未切换）
    gen2 = tmp_path / "ontology.lbdb.gen2"
    gen2.write_text("partial-", encoding="utf-8")

    assert resolve_db_path(db_path) == gen1
    assert resolve_db_path(db_path).read_text(encoding="utf-8") == "v1-content"

    # 重跑（模拟 CLI 重试）：新代 gen3 写完整后切换
    gen3 = tmp_path / "ontology.lbdb.gen3"
    gen3.write_text("v3-content", encoding="utf-8")
    switch_generation(db_path, gen3)
    assert resolve_db_path(db_path).read_text(encoding="utf-8") == "v3-content"
