"""进程级并发验收测试（docs/plans/2026-12-05-concurrency-locking-design.md 验收标准）

以真实子进程（`python -c` 脚本）验证跨进程语义，对应验收矩阵：

- 并发存活：N 进程并发写锁排队成功（锁错误率 0，绝不 hang）；fail-fast 按契约退出 5
- 无丢更新：N 进程并发 store，manifest 条目数守恒
- 原子可见性：写者高频切换代际指针，读者只见完整旧版或完整新版
- 读己之写：写进程返回后读进程立即可见
- 多读者并行：N 个 READ_ONLY 进程同时打开同一 Ladybug 库（官方 Scenario 2）
- 性能烟测：锁获取开销有界（防止退化为秒级等待）
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

from govio.fsutil import read_text_with_retry
from govio.graph.ladybug_generation import (
    materialize_new_gen,
    resolve_db_path,
    switch_generation,
)
from govio.graph.ladybug_graph import LadybugGraph
from govio.graph.ladybug_loader import import_csv_to_ladybug
from govio.locks import FileLock
from govio.observe_data.core.observe_store import MANIFEST_FILE, Manifest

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


def _run_child(code: str, args: list[str], cwd: Path, timeout: int = 120):
    """运行子进程脚本，返回 CompletedProcess（超时即失败）"""
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code), *args],
        cwd=cwd,
        env=_child_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=timeout,
        check=False,
    )


_LOCK_WORKER = """
import sys, time
from govio.locks import FileLock

lock_path, n = sys.argv[1], int(sys.argv[2])
for _ in range(n):
    lock = FileLock(lock_path)
    lock.acquire(timeout=60)
    time.sleep(0.002)
    lock.release()
print("OK")
"""

_FAIL_FAST_PROBE = """
import sys
from govio.errors import GovioLockError
from govio.locks import FileLock

try:
    FileLock(sys.argv[1]).acquire(fail_fast=True)
    print("ACQUIRED")
except GovioLockError as e:
    print("HOLDER_SEEN" if "pid=" in str(e) else "NO_HOLDER")
    sys.exit(5)
"""

_MANIFEST_WORKER = """
import sys
import pandas as pd
from govio.observe_data.core.observe_store import ObserveStore

worker_id, n = sys.argv[1], int(sys.argv[2])
store = ObserveStore()
for i in range(n):
    store.store(f"df_{worker_id}_{i}", pd.DataFrame({"x": [i]}), "ds", f"SELECT {i}")
print("OK")
"""

_POINTER_FLIPPER = """
import sys
from govio.graph.ladybug_generation import switch_generation

db_path, gen_a, gen_b, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
for i in range(n):
    switch_generation(db_path, gen_a if i % 2 == 0 else gen_b)
print("OK")
"""

_LADYBUG_WRITER = """
import csv
import sys
from pathlib import Path

csv_dir, db_path = Path(sys.argv[1]), sys.argv[2]
csv_dir.mkdir(parents=True, exist_ok=True)
with open(csv_dir / "PhysicalTable.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow([":ID(PhysicalTable)", "full_table_name", "name"])
    w.writerow(["PT1", "db.dbo.T1", "T1"])

from govio.graph.ladybug_generation import (
    gc_generations,
    materialize_new_gen,
    switch_generation,
)
from govio.graph.ladybug_loader import import_csv_to_ladybug

gen = materialize_new_gen(db_path, copy_current=False)
import_csv_to_ladybug(csv_dir, str(gen))
switch_generation(db_path, gen)
gc_generations(db_path)
print("OK")
"""

_LADYBUG_READER = """
import sys
from govio.graph.ladybug_graph import LadybugGraph

g = LadybugGraph(sys.argv[1], read_only=True)
rows = g.query("MATCH (t:PhysicalTable) RETURN t.id")
assert rows == [["PT1"]], rows
print("OK")
"""


# ---------------------------------------------------------------------------
# 并发存活
# ---------------------------------------------------------------------------


def test_cross_process_lock_serialization(tmp_path):
    """4 进程 × 10 次加锁-持有-释放：排队全部成功（锁错误率 0）"""
    lock_path = tmp_path / "x.lock"
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", textwrap.dedent(_LOCK_WORKER), str(lock_path), "10"],
            cwd=tmp_path,
            env=_child_env(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        for _ in range(4)
    ]
    for p in procs:
        stdout, stderr = p.communicate(timeout=120)
        assert p.returncode == 0, f"子进程失败: {stderr}"
        assert "OK" in stdout


def test_fail_fast_exit_code_5_with_holder(tmp_path):
    """持锁期间 fail-fast 探测：退出码 5 且报出持有者 pid"""
    lock_path = tmp_path / "x.lock"
    holder = FileLock(lock_path)
    holder.acquire()
    try:
        result = _run_child(_FAIL_FAST_PROBE, [str(lock_path)], tmp_path)
    finally:
        holder.release()
    assert result.returncode == 5
    assert "HOLDER_SEEN" in result.stdout


# ---------------------------------------------------------------------------
# 无丢更新（计数守恒）
# ---------------------------------------------------------------------------


def test_manifest_count_conservation_multiprocess(tmp_path, monkeypatch):
    """4 进程 × 5 次 store：manifest 条目数 = 20（载-改-存持锁，无丢更新）"""
    monkeypatch.chdir(tmp_path)
    workers, per_worker = 4, 5
    procs = [
        subprocess.Popen(
            [
                sys.executable,
                "-c",
                textwrap.dedent(_MANIFEST_WORKER),
                str(w),
                str(per_worker),
            ],
            cwd=tmp_path,
            env=_child_env(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        for w in range(workers)
    ]
    for p in procs:
        _, stderr = p.communicate(timeout=120)
        assert p.returncode == 0, f"子进程失败: {stderr}"

    final = Manifest.load()
    assert len(final.dataframes) == workers * per_worker
    assert MANIFEST_FILE.exists()


# ---------------------------------------------------------------------------
# 原子可见性 + 读己之写
# ---------------------------------------------------------------------------


def test_pointer_switch_atomic_visibility(tmp_path):
    """写者高频切换指针，读者循环读取：内容必为完整 v1 或完整 v2"""
    db_path = tmp_path / "ontology.lbdb"
    gen_a = tmp_path / "ontology.lbdb.gen1"
    gen_b = tmp_path / "ontology.lbdb.gen2"
    content_a, content_b = "A" * 4096, "B" * 4096
    gen_a.write_text(content_a, encoding="utf-8")
    gen_b.write_text(content_b, encoding="utf-8")
    switch_generation(db_path, gen_a)

    flips = 300
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            textwrap.dedent(_POINTER_FLIPPER),
            str(db_path),
            str(gen_a),
            str(gen_b),
            str(flips),
        ],
        cwd=tmp_path,
        env=_child_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    reads = 0
    while proc.poll() is None:
        resolved = resolve_db_path(db_path)
        content = resolved.read_text(encoding="utf-8")
        assert content in (content_a, content_b), f"读到半态: {resolved}"
        reads += 1
    _, stderr = proc.communicate(timeout=60)
    assert proc.returncode == 0, f"子进程失败: {stderr}"
    assert reads > 0


def test_read_your_writes_across_processes(tmp_path):
    """写进程（gen 写入 + 指针切换）返回后，读进程立即可见"""
    db_path = tmp_path / "ontology.lbdb"
    csv_dir = tmp_path / "csv"
    result = _run_child(
        _LADYBUG_WRITER, [str(csv_dir), str(db_path)], REPO_ROOT, timeout=180
    )
    assert result.returncode == 0, result.stderr

    g = LadybugGraph(str(db_path), read_only=True)
    rows = g.query("MATCH (t:PhysicalTable) RETURN t.id")
    assert rows == [["PT1"]]

    # 重跑写进程（幂等）后仍一致
    result = _run_child(
        _LADYBUG_WRITER, [str(csv_dir), str(db_path)], REPO_ROOT, timeout=180
    )
    assert result.returncode == 0, result.stderr
    g2 = LadybugGraph(str(db_path), read_only=True)
    rows = g2.query("MATCH (t:PhysicalTable) RETURN t.id")
    assert rows == [["PT1"]]


# ---------------------------------------------------------------------------
# 多读者并行（Ladybug 官方 Scenario 2）
# ---------------------------------------------------------------------------


def test_parallel_readonly_processes(tmp_path):
    """4 个 READ_ONLY 进程同时打开同一 .lbdb 并查询：全部成功"""
    csv_dir = tmp_path / "csv"
    db_path = tmp_path / "ontology.lbdb"
    result = _run_child(
        _LADYBUG_WRITER, [str(csv_dir), str(db_path)], REPO_ROOT, timeout=180
    )
    assert result.returncode == 0, result.stderr
    assert resolve_db_path(str(db_path)).exists()

    procs = [
        subprocess.Popen(
            [sys.executable, "-c", textwrap.dedent(_LADYBUG_READER), str(db_path)],
            cwd=REPO_ROOT,
            env=_child_env(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        for _ in range(4)
    ]
    for p in procs:
        stdout, stderr = p.communicate(timeout=120)
        assert p.returncode == 0, f"读者子进程失败: {stderr}"
        assert "OK" in stdout


# ---------------------------------------------------------------------------
# 性能烟测（CI 安全的宽松界；精确基准用 hyperfine 见设计文档）
# ---------------------------------------------------------------------------


def test_lock_acquire_overhead_smoke(tmp_path):
    """100 次同进程加锁-释放总耗时有界（防止退化为秒级等待）"""
    lock_path = tmp_path / "x.lock"
    start = time.monotonic()
    for _ in range(100):
        lock = FileLock(lock_path)
        lock.acquire()
        lock.release()
    elapsed = time.monotonic() - start
    assert elapsed < 10, f"锁开销异常: {elapsed:.2f}s / 100 次"


def test_manifest_roundtrip_smoke(tmp_path, monkeypatch):
    """manifest 载-改-存 + 读回路耗时有界"""
    import pandas as pd

    from govio.observe_data.core.observe_store import ObserveStore

    monkeypatch.chdir(tmp_path)
    store = ObserveStore()
    start = time.monotonic()
    for i in range(20):
        store.store(f"df_{i}", pd.DataFrame({"x": [i]}), "ds", f"SELECT {i}")
    elapsed = time.monotonic() - start
    assert elapsed < 30, f"manifest 写入开销异常: {elapsed:.2f}s / 20 次"
    assert len(Manifest.load().dataframes) == 20


# ---------------------------------------------------------------------------
# manifest 崩溃后仍可解析（配合 test_crash_injection 的击杀场景）
# ---------------------------------------------------------------------------


def test_manifest_json_always_parseable_after_stress(tmp_path, monkeypatch):
    """并发 store 压测后 manifest 仍是合法 JSON（原子写保证）"""
    monkeypatch.chdir(tmp_path)
    result = _run_child(_MANIFEST_WORKER, ["stress", "30"], tmp_path, timeout=120)
    assert result.returncode == 0, result.stderr
    # 生产同款带重试读取（Windows 替换瞬间目标名短暂锁定，裸 open 可能 PermissionError）
    data = json.loads(read_text_with_retry(MANIFEST_FILE))
    assert len(data["dataframes"]) == 30


def test_import_idempotent_across_generations(tmp_path):
    """同一 CSV 两次导入不同代：图内容一致（幂等）"""
    import csv as csv_mod

    csv_dir = tmp_path / "csv"
    csv_dir.mkdir()
    with open(csv_dir / "PhysicalTable.csv", "w", newline="", encoding="utf-8") as f:
        w = csv_mod.writer(f)
        w.writerow([":ID(PhysicalTable)", "full_table_name", "name"])
        w.writerow(["PT1", "db.dbo.T1", "T1"])

    db_path = tmp_path / "ontology.lbdb"
    digests = []
    for _ in range(2):
        gen = materialize_new_gen(str(db_path), copy_current=False)
        import_csv_to_ladybug(csv_dir, str(gen))
        switch_generation(str(db_path), gen)
        g = LadybugGraph(str(db_path), read_only=True)
        digests.append(g.query("MATCH (t:PhysicalTable) RETURN t.id, t.name"))
    assert digests[0] == digests[1]
