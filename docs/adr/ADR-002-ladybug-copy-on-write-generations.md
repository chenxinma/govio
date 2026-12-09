# ADR-002：Ladybug 写入采用 copy-on-write 代际指针

- **状态**：已接受
- **日期**：2026-12-07（历史决策补记）
- 补记素材：`docs/specs/graph.md`「并发契约（Ladybug）」与「Ladybug Generation」小节
  （已实施设计的收编，实现见 `src/govio/graph/ladybug_generation.py`）。

## 状态

已接受（已实施）。决策在实现 `ladybug_generation.py` 时成立，本篇把 spec 中的描述收编为
架构决策记录，后续改 Ladybug 写路径须先改本 ADR。

## 背景

Ladybug 是嵌入式本地图库（`.lbdb` 文件）。引擎硬约束：同一库文件**要么 1 个 READ_WRITE、
要么 N 个 READ_ONLY 连接，二者不可共存**（跨进程同理）。另有 Windows 文件语义限制：
`os.replace` 无法替换被打开的大文件，读者句柄竞争会在替换瞬间抛 PermissionError。

在此约束下，「原地写库」要么阻塞全部读者，要么与读者互斥失败；简单复制覆盖又会在
Windows 上因句柄占用失败。

## 决策

写入采用 **copy-on-write 代际指针**：

1. 写者把新数据写到**新代文件** `<db>.gen<N>`（增量模式复制当前代含 `.wal`）；
2. 加载成功后**原子切换**文本指针 `<db>.CURRENT`（tempfile + `os.replace`，带退避重试
   `govio.fsutil.atomic_replace` / `read_text_with_retry`）；
3. 读者经 `resolve_db_path` 解析指针到当前代，任意时刻只见完整旧版或新版（无半态）；
4. GC 保留当前 + 上一代，清理更早代与直连旧库；删除失败（被读者打开）留待下次 GC；
5. 写者串行化：`<db>.lock` advisory 锁（`govio.locks`，Windows `msvcrt.locking` /
   POSIX `fcntl.flock`，进程死亡自动释放）；锁冲突转译 `GovioLockError`（退出码 5，可重试）/
   `GovioLockFatal`（退出码 6）；
6. 读路径一律 `read_only=True`（`GraphFactory.create` 默认只读），唯一写者是 `meta graph`；
   只读打开不存在的库报 `FileNotFoundError`（只读模式不建库）。

## 后果

- 收益：读写并发不互斥（读者见完整旧版/新版）、规避 Windows 大文件替换限制、写者崩溃
  不留半态（指针未切换即旧代仍完整）；
- 代价：写放大（每轮写入一份新代文件）与磁盘占用（峰值约两代），由 GC 收敛；
- 约束：loader 加载与代际切换解耦（loader 可对任意路径独立使用）；指针/布局
  （`ontology.lbdb` 直连旧部署 / `.gen<N>` 代际 / `.CURRENT` 指针）是持久化格式，
  变更需兼容旧布局；
- 推翻条件：Ladybug 引擎原生提供崩溃安全的并发写或原子替换语义。
