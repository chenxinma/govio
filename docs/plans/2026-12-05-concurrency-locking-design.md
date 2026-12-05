# CLI 并发锁架构设计（Ladybug / DuckDB 并发访问）

> 状态：已实施并随 v0.8.2 发布（T1–T4、T6、T7 落地于 PR #27 / PR #28；T5 可选增强未实施，详见下方任务表）
> 关联 spec：`docs/specs/graph.md`、`docs/specs/metadata.md`、`docs/specs/observe-data.md`（实施时同步补充"并发契约"章节）

## 背景

`govio-cli` 被并行调用（CI 扇出、多数据源并行导入、脚本并发）时，对 Ladybug 图库
（`.lbdb`）与 DuckDB 数据源（`.duckdb`）的访问出现锁失败/锁超时。经代码走查与引擎
官方并发规范比对，确认这不是"超时参数太小"的问题，而是三类不同性质的缺陷叠加：

| # | 位置 | 问题 | 性质 |
|---|---|---|---|
| 1 | `src/govio/core/graph_factory.py`（Ladybug 分支） | `LadybugGraph` 未传 `read_only`，默认以 READ_WRITE 打开。`meta graph` 生成 assets、`meta recommend` 等**纯读路径也抢写锁** | 锁饥饿 |
| 2 | `src/govio/cli/query.py` | 仅 `query` 命令使用 `read_only=True`，读写分离只做对一处 | 不一致 |
| 3 | `src/govio/graph/ladybug_loader.py` `_connect` | rebuild 从 `_drop_all_tables` 到 COPY 结束全程持有 RW 连接，写锁时长 = 整个导入时长 | 长事务 |
| 4 | `src/govio/metadata/duckdb_loader.py` | `read_only=True` 正确，但 DuckDB 语义是"存在任一写进程时只读连接也无法打开"；外部写者占用 `.duckdb` 时 CLI 报 `Could not set lock on file` | 引擎硬约束 |
| 5 | `src/govio/observe_data/core/observe_store.py` `Manifest.save()` | `manifest.json` 无锁 read-modify-write + 非原子写；并行 `observe load` 丢更新/写撕裂 | 正确性缺陷（静默数据损坏） |

### 引擎并发硬约束（厂商文档原文语义）

**Ladybug**（docs.ladybugdb.com/concurrency）：

- 同一数据库文件：**要么 1 个 READ_WRITE Database 对象，要么 N 个 READ_ONLY 对象，二者不可共存**（跨进程同样受限，锁为文件权限标志）；
- **RO 进程与 RW 进程不可同时打开**（写者的磁盘布局变更会使 RO 端 buffer cache 失真）；
- 官方对"多进程读写"的标准答案是 **API Server 模式**：一个进程持有 RW，其余经 HTTP/gRPC 委托（参照 LadybugDB/api-server）；
- 锁冲突报错：`RuntimeError: IO exception: Could not set lock on file`。

**DuckDB**（duckdb.org/docs/connect/concurrency）：

- 单进程 READ_WRITE，或多进程 READ_ONLY，**两者不可混合**；存在任一写进程时，`read_only=True` 打开同样失败（duckdb#17158）；
- 进程内多线程并发读写由 MVCC 保证（对本设计的意义：服务化模式下多请求并发安全）。

## 并发契约（读写范围）

> 2026-12-05 与需求方确认的范围选定。

| 资源 | 写者（W） | 读者（R） | 引擎约束 |
|---|---|---|---|
| **Ladybug 图库**（`.lbdb`，数据治理知识支持） | **仅 `meta graph`**（loader 的 rebuild/upsert、`meta graph delete` 删文件） | `query`、`meta recommend`、`meta graph` 的 assets 生成步骤、**以及未来一切知识支持 Cypher，全部只读** | 1RW xor NRO；RO 与 RW 不可共存 |
| **DuckDB 数据源**（`.duckdb`） | **无（govio 永不写）** | `meta meta --source duckdb`、`observe load` | 只读可多进程；外部写者存在时只读打开失败 |
| **MySQL / Postgres / Trino 数据源** | **无（govio 永不写）** | `meta meta`、`observe load` 的 SQL 查询 | 服务端无并发问题；风险仅在 SQL 越权写 |
| **Govio 私有状态**（`manifest.json`、parquet、config） | `observe load/release`、`onboard` | `observe info/compare/chart` | 无引擎保护，需自建锁 + 原子写 |

形式化：

```
W(ladybug)    = { meta graph }
W(datasource) = ∅                          # DuckDB/MySQL/Postgres/Trino 全部只读
W(govio_state)= { observe load, observe release, onboard }
R(*)          = 其余全部命令（含未来一切知识支持 Cypher）
```

**收益**：写者集合收敛到几乎单点，写者串行化只需覆盖 `meta graph` 一条命令路径；
`query` / `recommend` / `observe` 在理想态完全无锁并行。

## 目标 / 非目标

**目标**

1. 任意并行组合下命令要么成功、要么在超时内 fail fast（含持有者身份与重试指引）——**永不 hang、永不损坏、永不越权写**；
2. 读路径全部 READ_ONLY 打开，读并发对 Ladybug/DuckDB 均合法；
3. 写窗口最小化，读者任意时刻见完整旧版或完整新版（原子可见性）；
4. 崩溃安全：进程死亡自动释放锁（零 stale lock 清理逻辑），重跑幂等；
5. 锁争用可观测（持有者、等待时长、重试计数）。

**非目标**

- 不改变图数据模型与 CSV 约定；
- 不引入常驻服务作为硬依赖（`govio serve` 为可选增强，默认直连模式须独立可用）；
- 不解决外部工具写 `.duckdb` 的并发问题（govio 只能只读 + 快照解耦）。

## 设计

### L0 读写分离与错误分类（消除 ~70% 冲突）

**读路径统一 READ_ONLY**

- `GraphFactory.create(config, *, read_only: bool = True)`：新增参数，默认只读；
  `meta graph` 的 loader 路径显式传 `read_only=False`。`LadybugGraph.__init__` 已支持
  `read_only` 参数，改动集中在工厂与调用点；
- 调用点清单（实施时逐一核对）：`cli/query.py`、`cli/std_recommend.py`、
  `cli/meta/graph_ops.py`（`_generate_assets` 等读取方）、`core/assets_generator.py` 的
  消费方——全部只读；唯一写者是 `graph/ladybug_loader.py` 与 `meta graph delete`。

**错误分类与退出码**

- 新增 `govio/errors.py`：
  - `GovioLockError`（可重试）：锁被占用，退出码 **5**，stderr 打印持有者
    （pid/hostname/开始时间）与 `--wait`/`--fail-fast` 指引；
  - `GovioLockFatal`（需人工）：如 DuckDB 被外部写者占用、锁文件损坏，退出码 **6**；
- Ladybug 的 `RuntimeError: ... Could not set lock on file` 与 DuckDB 的
  `IOException: Could not set lock on file` 统一转译为上述类型，不透出裸引擎异常。

**DuckDB 连接管理**

- `DuckDBLoader` 一次 import 复用一个连接（现每方法新建三次），降低锁开销；
- 打开失败时报出可操作错误："`<path>` 正被 PID xxx 以写模式占用；govio 只读访问需待
  其关闭，或使用 `meta meta` 导出快照后离线消费"。

### L0' SQL 只读防护（数据源永不写）

双层防护：

1. **会话级只读事务**：MySQL/Postgres 执行前 `START TRANSACTION READ ONLY`（或
   `SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY`）；Trino 侧仅允许
   `SELECT`/`SHOW`/`DESCRIBE` 语句；
2. **语句白名单**：`observe load` 的自由 SQL 经轻量校验（拒绝
   `INSERT/UPDATE/DELETE/MERGE/CREATE/DROP/ALTER/COPY/ATTACH/PRAGMA` 等写/DDL 语句），
   校验失败给出明确错误。

纵深防御建议（文档化，不强制）：使用只读数据库账号（MySQL `GRANT SELECT`）。

### L1 写者串行化与崩溃安全写

**advisory lock（进程级互斥）**

- 引入 `filelock`（跨平台封装 Windows `LockFileEx` / POSIX `flock`）；
- 覆盖面（写者集合极小）：`meta graph` 的图写入、`ObserveStore` 的 manifest 更新、
  `onboard` 的 config 写入；
- 锁文件内容四行：`govio-lock / pid / hostname / 持有开始时间`（LibreDB 范式），
  错误消息可指出"谁在写"；
- OS 级锁在进程死亡时由内核自动释放，**不做 stale lock 清理**（pid 文件租约只在
  L2 守护进程场景考虑）；
- 等待策略：`--wait <seconds>`（默认 30s，指数退避 + jitter），`--fail-fast` 立即
  失败（CI 推荐）；重试计数进日志。

**manifest 原子写**

- `Manifest.save()` 改为：flock 序列化 + `tempfile.mkstemp(dir=同目录)` +
  `os.replace`（Netflix Metaflow PR#3006 范式）——消灭丢更新与写撕裂。

### L1' copy-on-write + 代际指针（解决 RO/RW 不可共存）

Ladybug 的 RO 读者与 `meta graph` 写者**不可同时打开同一文件**（引擎语义，非锁实现
问题）。对策：

- `meta graph` 写入**代际文件** `ontology.lbdb.gen<N>`（含其 WAL），完成后以
  **`CURRENT` 指针文件**（内容为当前代文件名，`os.replace` 原子替换一个小文本）
  切换；读者先读 `CURRENT` 指针再打开对应代文件；
- **为什么不用直接 `os.replace` 大文件**：Windows 下目标文件被其他进程 open 时
  `os.replace` 抛 `PermissionError`（不同于 POSIX"替换后旧句柄仍有效"）；代际指针
  完全绕开该限制，且旧代天然可作回滚；
- 旧代 GC：保留最近 1 代，切换成功且无读者（锁 + 短延迟）后删除更早代；
- 读侧封装：`LadybugGraph` 增加代际解析（读 `CURRENT` → 打开），调用方无感。

### C2 DuckDB 外部写者：快照出口

govio 不写 `.duckdb`，写者只可能是用户流水线。govio 无法消除，只能：

- 只读打开失败时给出可操作错误（L0 已覆盖）；
- **快照出口**：`meta meta` 本身即"导出 CSV 快照"模式；`observe load` 结果落
  parquet。后续 `recommend` / `graph` / `compare` 只消费不可变中间产物，切断对
  `.duckdb` 的在线依赖。文档中明确推荐工作流：**抽取在写者空窗期进行，消费永远
  基于快照**。

### L2 `govio serve`（可选扩展，多进程持续读写场景）

按 Ladybug 官方 Scenario 3（API Server 模式）：

- 守护进程持有唯一 RW `Database` 对象，进程内多 `Connection` 并发（引擎事务管理器
  保证安全，MVCC 同理适用 DuckDB）；
- `govio-cli` 自动探测守护进程（socket/pipe 存在性 + 握手），存在则将**写请求**
  委托执行（JSON-RPC over Unix socket / Windows named pipe）；不存在则回退 L0/L1
  直连模式，行为透明；
- 参照 gbrain `serve`/`sync` 委托设计："sync is delegated to the serve process,
  which already owns the single-writer connection"；
- 附带收益：Ladybug Explorer 的 Docker 锁失明问题（官方已知 issue）因锁所有权收敛
  到单进程而消失。

### 强制执行（让"只读"不靠自觉）

| 层 | 手段 |
|---|---|
| 代码 | 读路径一律 `read_only=True`；写者调用点唯一且显式 `read_only=False`；禁止旁路 `duckdb.connect`（集中于 `DatabaseManager`/`DuckDBLoader`） |
| SQL 防护 | 只读事务 + 语句白名单（L0'） |
| CI 契约测试 | 静态断言：读路径模块不得出现 `read_only=False`/写 SQL；运行时断言：并发压测中任何越权写调用即 fail |

### 可观测性

- 锁等待时长、持有者、重试次数进日志；`meta graph` 的 import report 扩展
  `lock_wait_ms`、`write_window_ms` 字段；
- exit code 契约：`5` 可重试锁冲突 / `6` 需人工介入，编排系统可编程处理。

## 验收标准

| 维度 | 标准 | 验证方法 |
|---|---|---|
| 并发存活 | N=8 进程 × 500 次混合读写，锁错误率 = 0（排队成功或按契约 fail-fast，绝不 hang） | 并发压测矩阵入 CI |
| 崩溃安全 | 任意时点 `kill -9`/`taskkill /F` 后重启：无 stale lock、数据可恢复、重跑幂等 | 崩溃注入脚本 |
| 原子可见性 | `meta graph` 重建期间读者看到的图要么旧版要么新版，节点/边计数必为两值之一 | 读写并发 + 图哈希断言 |
| 读己之写 | 写命令返回后并发读立即可见 | 顺序/并发混合测试 |
| 无丢更新 | N 进程各 `observe load` 一次，manifest 条目数 = N | 计数守恒检查器 |
| 越权写防护 | 对数据源执行写 SQL 被拒绝且报错明确 | 契约测试 |
| 性能不回退 | 单进程端到端耗时增加 < 2%；RO 读并发近线性 | hyperfine 基准 |
| 跨平台 | Windows（LockFileEx/代际指针）与 Linux（flock）行为一致 | 双平台 CI |
| 错误可编程 | exit 5/6 稳定，stderr 含持有者 PID 与重试指引 | 契约测试 |

## 实施任务分解（与任务清单对应）

| 任务 | 内容 | 依赖 | 状态 |
|---|---|---|---|
| T1 | L0：`GraphFactory.read_only` + 读写分离调用点改造 + `GovioLockError`/退出码 5/6 + 引擎锁异常转译 | — | ✅ PR #27（v0.8.2） |
| T2 | L0'：数据源 SQL 只读防护（只读事务 + 语句白名单） | — | ✅ PR #27（v0.8.2） |
| T3 | L1：advisory lock（filelock）+ `Manifest` 原子写 | T1 | ✅ PR #27；PR #28 增补 Windows 句柄竞争退避重试（`fsutil`） |
| T4 | L1'：`meta graph` copy-on-write + `CURRENT` 代际指针 + 旧代 GC | T1 | ✅ PR #27（v0.8.2） |
| T5 | L2：`govio serve` 守护进程 + CLI 委托（可选增强） | T4 | ⏸ 未实施（可选，暂无多进程持续读写场景） |
| T6 | 并发验收测试矩阵 + 崩溃注入 + 基准，入 CI | T3, T4 | ✅ PR #28（v0.8.2）：14 例子进程验收 + 4 例崩溃注入 + 性能烟测，入 CI 双平台矩阵 |
| T7 | spec 同步：`graph.md`/`metadata.md`/`observe-data.md` 增补"并发契约"章节 | T1–T4 | ✅ PR #27（graph/metadata/observe-data/cli/README 全部增补） |

> 实施记录：T1–T4、T7 落地于 PR #27（`ccbb050`）；T6 落地于 PR #28（`efdfa3d`，含 T6 子进程 stdio UTF-8 固定、崩溃注入竞态加固与 Ladybug 原生 OpenSSL CI 补齐），随 **v0.8.2** 发布（tag `v0.8.2` @ `7cb1ea9`，发版实测见 `docs/release.md`）；验收测试基线 634 passed / 18 skipped，CI ubuntu/windows 双平台全绿。T5 为可选增强，暂缓。

## 文档同步计划

- `docs/specs/graph.md`：Ladybug 并发契约（1RW xor NRO、代际指针、写者唯一性）；
- `docs/specs/metadata.md`：DuckDB/MySQL/Trino 只读契约、快照出口工作流；
- `docs/specs/observe-data.md`：manifest 原子写与锁、exit code 语义；
- `docs/specs/cli.md`：`--wait`/`--fail-fast` 参数、退出码 5/6 契约。

## 参考

- Ladybug 官方并发文档：https://docs.ladybugdb.com/concurrency/（1RW xor NRO、API Server 模式、Explorer 锁失明已知 issue）
- DuckDB 并发文档：https://duckdb.org/docs/connect/concurrency；duckdb#17158（read_only 打开被写者阻塞）
- SQLite WAL / busy_timeout 实践：https://sqlite.org/wal.html
- Netflix Metaflow PR#3006：flock + tempfile + `os.replace` 崩溃安全 JSON 更新
- LibreDB 锁文件设计（pid/hostname/nonce 四行）；zotio fail-fast 写者契约；gbrain serve/sync 委托模式
