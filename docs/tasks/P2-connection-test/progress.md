# P2 进度记录：连接测试标准化（round10 P2）

> 任务：docs/task-plan.json round10 P2。分支 `feat/p2-connection-test`，基于
> P1 分支 `feat/p1-credential-single-source`（PR #39 已开、CI 全绿、未合 main），
> P1 凭据基座（resolve_credential / mask_password / URL 对象口径）直接复用。
> 凭据纪律全程沿 docs/tasks/N1-import-schema-all-sources/FRD.md §4（明文密码
> 不进 argv/stdout/stderr/日志/异常堆栈，报错一律 mask_password 脱敏）。
> 只在本地提交，不 push、不开 PR、不合并、不升版、不改 pyproject 依赖。

## 实现过程

1. **通读任务输入**：task-plan.json round10 P2 条目（goal/deliverables/
   acceptance/nonGoals/risks/ownFiles）+ owner 决策 1（--test-datasource 独立
   测试入口只测不落盘，不与 --add-datasource 保存语义组合）、N1 FRD §4、
   AGENTS.md（风格/utf-8/Documentation Sync Rule/门禁三连）、P1 progress.md
   （取舍 1/5/6：cli.md 授权口径、DataSourceConfig 无名字段、encrypt_value
   双点位打桩）；确认 pyproject import-linter 五契约均不涉根级模块——dbtest
   与 dburl/crypto 同层，sqlalchemy/duckdb/trino 全部函数内导入（与 owner
   决策 5 的 make_url 函数内导入同口径）。
2. **src/govio/dbtest.py（新增，基座层）**：`test_connection(url: str | URL,
   password=None, connect_args=None, timeout=10) -> ConnectionTestResult(ok,
   message)`（frozen dataclass），全程不抛异常、一切失败收敛为 ok=False +
   一行脱敏消息。SQLAlchemy 源（mysql/postgres/trino）`create_engine(URL 对象)
   .connect()` + `SELECT 1`，scheme 归一复用 `_resolve_sqlalchemy_target`
   （函数内导入，见取舍 1）；`duckdb://` 单独路径——文件/目录存在性校验 +
   `read_only` 打开 + `SELECT 1`（目录模式为内存连接 + file_search_path，与
   `DatabaseManager._ensure` 口径一致），锁冲突经 `translate_lock_error` 转译、
   未命中锁文案兼容表回退引擎原始消息（见取舍 4）；超时按方言尽力注入
   （mysql/pg `connect_timeout` 秒、trino 驱动签名探测 `request_timeout` 回退
   `timeout`、签名不可探测则不注入），注入被驱动拒绝（TypeError）回退无超时
   重试并在 message 如实标注；用户显式 connect_args 同名键优先不覆盖；报错
   分类「连不上」/「连上但探测语句失败」（risks 3），trino 惰性 connect 的
   连接级异常按类型名归「连不上」（见取舍 3）；异常经 `mask_password` +
   剥 SQLAlchemy 背景链接尾缀收敛为一行，URL 以
   `render_as_string(hide_password=True)` 展示。
3. **observe_data/core/database.py**：`DatabaseManager.ping(datasource) ->
   ConnectionTestResult` 薄封装——复用 `config.sqlalchemy_url`（内部即
   resolve_credential 凭据单点）解密回填 URL 对象后交 `test_connection`；
   duckdb 无凭据字符串 URL 直传（与 `_ensure` 分支口径一致）；每次独立建连
   即弃、不进 `_engines`/`_duckdb_conns` 缓存；凭据解析失败收敛为 ok=False
   可读结果（不抛堆栈），数据源不存在抛 ValueError（与 `execute_sql` 契约
   一致）；不加 CLI 子命令（nonGoals）。dbtest 为 database.py 模块级导入
   （govio 内部轻量依赖，按需导入约定仅针对第三方重模块）。
4. **cli/onboard.py + cli/main.py（非交互）**：`onboard_test_datasource_cli`
   ——配 `--url`（必填）、可选 `--password`（URL 已含密码时拒绝，与
   `_apply_add_datasource` 同款校验）/`--connect-args`；旗标校验矩阵：与
   `--backend`/`--db-path`/`--host`/`--port`/`--graph`/`--add-datasource`/
   `--remove-datasource`/`--overwrite` 全互斥（只测不落盘）；成功 `✅` 退出 0、
   失败 `❌` + 一行脱敏原因退出 1；全程不读写 config.yaml（零 ConfigManager
   触碰）。main.py 装配 `--test-datasource` 旗标并在 dispatch 最前分流
   （校验在入口内，与 onboard_graph_cli/onboard_datasource_cli 自校验矩阵的
   既有模式一致）。
5. **cli/onboard.py 交互流（prompt_datasource_config）**：添加数据源收集完
   name/URL/connect_args 后自动测试一次——成功一行 `✅` 不打扰；失败展示脱敏
   错误 → 「是否重试连接测试？」（默认是）→「连接不可用，是否仍要保存该
   数据源？」（默认否；保存则标注「连接未验证」）→ 放弃不落盘（返回的
   datasources 不含该条目）。
6. **测试新增（tests/ 共 +61 默认运行 + 15 integration）**：test_dbtest.py **34 例**（scheme 归一/超时
   注入/用户参数优先/URL 对象入参/password 回填/脱敏与单行收敛/报错分类/
   trino 连接级异常归类/回退标注/引擎连接即弃/duckdb 文件·目录·缺失·空路径·
   同进程锁·跨进程锁·URL 对象分支/真实驱动非法 connect_args 快速失败/ping
   复用 resolve_credential 间谍断言·明文直构·duckdb 字符串直传·数据源不存在·
   凭据失败收敛·不缓存·真实 duckdb 端到端/不可达主机 10.255.255.1 超时生效
   宽松时间断言）；test_onboard_noninteractive.py **+22**（TestTestDatasource：
   成功 ✅ 退出 0/失败 ❌ 退出 1/旗标矩阵参数化 8 组/--url 必填/密码冲突/
   --password 与 --connect-args 透传/config.yaml 逐字节零写入（成功失败双
   路径）/无配置不创建/CLI 路由与 --password 透传/CLI 冲突旗标/驱动报错内嵌
   明文密码的 CLI 输出脱敏/真实 duckdb 文件端到端 ✅/❌/--help 列新旗标）；
   test_onboard.py **+5**（TestInteractiveConnectionTest：成功单测即存、失败→
   重试→成功、失败→放弃不落盘、失败→仍要保存、真实 test_connection 交互输出
   脱敏）；test_real_dbtest.py **15 例 integration**。
7. **文档同步（Documentation Sync Rule）**：docs/specs/cli.md（子命令表、
   Routing 优先级第 1 位、交互向导行为加自动测试条目、新增「Connection test
   flag (--test-datasource, test-only)」节含旗标语义/互斥矩阵/argv 风险提示/
   示例、Key Functions 补 onboard_test_datasource_cli）、docs/specs/
   observe-data.md（core 模块表 database.py 行补 ping、DatabaseManager Methods
   节补 ping 语义、新增「govio.dbtest —— 连接测试标准化（基座层）」节：
   签名/方言口径表/行为约定五条）、docs/specs/README.md 模块表补 govio.dbtest
   行、AGENTS.md File Organization 补 dbtest.py 行、skills/govio/SKILL.md +
   skills/govio-meta/SKILL.md + skills/govio-observe/SKILL.md（onboard 连接
   测试用法与前置条件诊断提示）。
8. **wslc 真实库验证**：mysql:8 / postgres:17 / trino:483（宿主端口
   13306/15432/18080，容器名 govio-p2-* 前缀避免与 N1 用例撞名），
   GOVIO_REAL_DB=1 下 tests/test_real_dbtest.py **15 用例通过（72s）**：四源
   类型（含本地 duckdb 文件）test_connection / ping / --test-datasource 端到端
   各一遍（✅ 退出 0、HOME 隔离断言零落盘、--password 独立传参真实认证），
   错误口令（mysql 1045）/错误端口（postgres 15999 拒绝）负例各一（一行可读
   脱敏 + ❌ 非零退出，输出不含明文密码）；用完 `wslc stop` + `wslc remove`
   清理，`wslc list` 无残留。

## 关键取舍

1. **dbtest ↔ database.py 的 import 方向**：ping 需要 dbtest，dbtest 的
   scheme 归一需要 `database._resolve_sqlalchemy_target`（任务输入明示「直接
   复用，不要重造」）——两向必有一处函数内导入。选择：database.py 模块级
   import dbtest（govio 内部轻量模块，按需导入约定仅针对 duckdb/sqlalchemy/
   pandas 第三方重模块），dbtest 函数内 import `_resolve_sqlalchemy_target`
   并注释循环依赖原因。lint-imports 5 契约全过（根级模块无契约边；人工约束
   「新增根级共享模块不得引入包间新边」——dbtest 模块级仅依赖
   crypto/dburl/errors 基座，observe_data 边为函数内单向复用且任务明示授权）。
2. **超时注入按 source 而非原始 scheme 分发（自测抓出的真 bug）**：
   `normalize_scheme("postgresql+psycopg")` 得 "postgresql" 而非 "postgres"，
   初版按原始 scheme 分发导致 `postgresql://` 系 URL 未注入 connect_timeout
   ——实测不可达主机 psycopg 挂 130s。改为按 `dburl.scheme_to_source` 归一后
   的 source（postgresql→postgres）分发，用例钉住 postgresql URL 注入断言 +
   不可达主机 timeout=2 于宽松上限 10s 内返回。
3. **trino 惰性 connect 的报错归类**：trino 方言 `engine.connect()` 零网络
   I/O（实测不可达主机 connect 秒过、SELECT 1 才抛 TrinoConnectionError），
   按位置归类会把「连不上」误报成「探测语句失败」。按异常类型名
   （TrinoConnectionError/TrinoAuthError，检查 exc/.orig/__cause__/__context__
   链，名称匹配不硬依赖 trino 导入）归「连不上」；其余探测失败（如权限受限
   的 TrinoUserError）仍归「连上但探测语句失败」。trino request_timeout 实测
   不可达主机耗时 ≈ timeout×3（HTTP 客户端内部重试，实测 9.97s@timeout=3）
   ——超时为「尽力而为」单请求口径。【评审 M2 修正】首次交付时 dbtest 模块
   注释与 observe-data.md 两处实际只有一般性「尽力而为」表述，本段「已如实
   写明」声称与事实不符；处置后单请求口径与 ×3 放大事实已补入 dbtest.py
   模块 docstring（超时 bullet）与 docs/specs/observe-data.md govio.dbtest 节
   （trino 超时单元格），risks 2 要求的两处落点自此成立。
4. **duckdb 锁的 Windows 文案不在 errors.py 兼容表**：实测跨进程占用报
   "IO Error: Cannot open file …: 另一个程序正在使用此文件"（同进程双开报
   "Can't open a connection to same database file…"），均不命中 `_LOCK_MARKERS`
   （translate_lock_error 返回 None），而 errors.py 不在 P2 ownFiles。取舍：
   转译命中用 GovioLockFatal 统一指引文案，未命中回退引擎原始消息（同样一行
   可读、Windows 形态含占用进程 PID），不动 errors.py；用例只断言「连不上:
   duckdb 打开失败」前缀 + 单行收敛，平台无关。
5. **ping 的凭据失败分支收敛为结果而非异常**：`sqlalchemy_url`（resolve_
   credential）对脱敏缺密文/解密失败抛 ValueError——ping 捕获后收敛为
   `ConnectionTestResult(False, "连不上: 数据源 'x' 凭据解析失败: …")`
   （ping 契约：连接性问题一律结构化返回）；数据源不存在仍抛 ValueError
   （与 execute_sql/get_engine 的既有内核契约一致，observe-data.md「内核不
   感知命令行」节口径不变）。
6. **--test-datasource 校验矩阵放 onboard.py 入口内**：main.py 只负责路由
   优先级（--test-datasource 先于 --backend 分流），旗标互斥/--url 必填/
   密码冲突校验全在 `onboard_test_datasource_cli` 内（与 onboard_graph_cli/
   onboard_datasource_cli 自校验的既有模式一致，函数级与 CLI 级用例可分别
   打点）。既有「--url 无 --add-datasource」报错文案不动（X33 存量契约，
   --test-datasource 已在 help 与文档中给出第二条出路）。
7. **pytest 收集陷阱**：`from govio.dbtest import test_connection` 进测试
   模块会因 test_* 命名被收集为用例（首轮实跑产出 1 collection error）。
   两个测试文件统一别名导入（`_test_connection`）并注释原因。
8. **duckdb URL 对象防御分支**：`make_url("duckdb:///C:/…")` 渲染带首斜杠
   （`Path("/C:/…")` 不识别），且两斜杠形态盘符会被误拆 host——主路径
   （CLI --url 字符串 / ping 字符串直传）不经 make_url 不受影响；URL 对象
   防御分支按盘符形态剥首斜杠，仅三斜杠形态可往返（模块内注释写明），用例
   钉住真实文件往返。
9. **argv 密码风险口径（risks 1）**：--test-datasource --password 与既有
   --add-datasource --password 的 ps 可见性一致，不新增泄漏面；cli.md 新增节
   与 onboard_test_datasource_cli docstring 均提示优先交互流输入。

## 验证结果

- **门禁三连全绿**：`uv run --no-sync ruff check .`（All checks passed）、
  `uv run --no-sync ruff format --check .`（138 files already formatted）、
  `uv run --no-sync python -m pytest tests/ -q`（**934 passed, 37 skipped**；
  skip 均为 GOVIO_REAL_DB 门控的 integration 用例，较 P1 基线 873+22 净增
  61 用例、零回归；另有 15 例 integration 默认 skip）；`uv run --no-sync lint-imports`（**Contracts: 5 kept,
  0 broken**）。
- **acceptance 逐条**：
  - --test-datasource 可用 URL 退出 0 / 错误口令·主机不可达·端口错误退出非零
    且一行可读脱敏报错：打桩 `TestTestDatasource`（成功 ✅/失败 ❌ 出口）+
    真实不可达主机 `test_timeout_unreachable_host_returns_within_budget` +
    真实库 `test_wrong_password_mysql` / `test_wrong_port_postgres`（CLI 层
    code 1 + ❌ + 输出不含明文密码）；config.yaml 零写入：
    `test_config_byte_identical_after_success_and_failure`（既有配置逐字节
    不变断言，成功/失败双路径）+ `test_no_config_created` + 真实库 CLI 用例
    HOME 隔离断言不产生配置文件；
  - 四源类型均可测：本地 duckdb 单元用例（文件/目录/缺失/锁）+ wslc 真实库
    integration（mysql/postgres/trino/duckdb × test_connection/ping/CLI）；
  - 输出、异常消息、进程内中间态不含明文密码：
    `test_mysql_normalized_url_and_timeout_injected`（message 打码 + URL 对象
    渲染）、`test_connect_failure_single_line_masked`、
    `test_password_param_backfilled_into_url_object`（特殊字符密码只进 URL
    对象）、`test_no_plaintext_password_in_exception_path`（编码形态兜底）、
    `test_cli_failure_output_masks_password` /
    `test_failure_output_masked_with_real_test_connection`（CLI 与交互流
    stdout/stderr 断言）、真实库 `--password` 独立传参与负例的 out+err 断言；
  - 超时生效：`test_timeout_unreachable_host_returns_within_budget`
    （mysql/postgresql 参数化，timeout=2 于 10s 宽松上限内返回；实测各 ≈2.2s）
    + `test_postgres_normalized_and_timeout_injected` /
    `test_trino_http_scheme_and_request_timeout`（注入断言）；
  - 交互流失败可重试或放弃、放弃不落盘：`TestInteractiveConnectionTest`
    5 例（重试→成功保存 / 放弃返回 None / 仍要保存标注连接未验证）；
    --help 列出新旗标：`test_help_lists_new_flags` 补 --test-datasource；
  - 新增用例覆盖：旗标矩阵（8 组参数化 + CLI 级 1 例）、test_connection 各源
    类型分支（duckdb 路径不存在/同进程与跨进程被锁/mysql/pg/trino 打桩建连）、
    ping 复用（resolve_credential 间谍断言 + 解密回填 URL 对象断言）、报错
    脱敏（上列全部）；门禁三连 + 全量 pytest 绿。
- **真实库（wslc，GOVIO_REAL_DB=1）**：tests/test_real_dbtest.py **15 passed
  （72s）**——四源 test_connection 4 + ping 4 + CLI 端到端 5（含 --password
  独立传参）+ 负例 2（错误口令/错误端口，含 ping 与 CLI 层脱敏断言）；容器
  govio-p2-mysql8 / govio-p2-pg17 / govio-p2-trino483 用完 stop+remove，
  `wslc list` 无残留；密码运行期 secrets 生成（GitGuardian：不落明文字面量，
  GOVIO_IT_PASSWORD 可固定复现），Fernet 密钥落 tmp（不触 ~/.govio/.key）。
- **uv.lock 纪律**：全程 `uv run --no-sync`，每次提交前 `git status` 复核，
  五个 commit 均不含 uv.lock 变更。

## 遗留风险

1. **trino 超时的重试放大**：trino 超时为单请求口径，HTTP 客户端（urllib3）
   对连接失败内部重试，实测总耗时 ≈ request_timeout×3（默认 10s → 不可达
   主机最长 ~30s）；该事实已写入 dbtest.py 模块 docstring 与 observe-data.md
   govio.dbtest 节（评审 M2 处置后补齐），若后续要求总时长硬上限需引入
   http_session 定制（本轮 nonGoal：不做连接池/复用优化）。
2. **duckdb 锁文案兼容表未含 Windows 形态**（取舍 4）：translate_lock_error
   对 Windows 跨进程占用返回 None，dbtest 回退引擎原始消息（可读但无 govio
   统一指引文案）；errors.py 不在本轮 ownFiles，加固（_LOCK_MARKERS 补
   "another program is using this file"/"file is already open" 类文案）留后续
   轮次统一处理（DatabaseManager._ensure 同样受益）。
3. **--test-datasource 不支持按已落盘数据源名测试**（owner 决策 1 /
   nonGoals）：已落盘数据源的程序化测试走 DatabaseManager.ping，CLI 面无
   对应子命令（后续有需求再立项命令面）。
4. **dbtest ↔ database.py 函数级循环边（评审 M1，不修，父代理裁决记录）**：
   `_resolve_sqlalchemy_target` 与两张别名表（`_SQLALCHEMY_URL_ALIASES` /
   `_TRINO_URL_HTTP_SCHEMES`）住在 observe_data/core/database.py，dbtest（基座
   层）函数内导入复用形成函数级循环边。父代理确认：「直接复用 P1 基座
   （_resolve_sqlalchemy_target）」指令出自任务 brief（非 task-plan round10 P2
   文本），dburl.py 不在 P2 ownFiles 且 N1 FRD §3 禁止复制别名表——函数级
   导入是约束下合理解，评审判定 minor 不阻塞。**reviewer 纠正的事实**：
   lint-imports「5 kept, 0 broken」是因五份契约均不覆盖根级模块（govio.dbtest
   不在任何契约的 source/forbidden 清单），而非函数级导入躲过静态检查
   （import-linter 同样解析函数内 import）。**后续轮次建议**：把
   `_SQLALCHEMY_URL_ALIASES`/`_TRINO_URL_HTTP_SCHEMES`/`_resolve_sqlalchemy_target`
   下沉 dburl.py（基座层单点），database.py re-export 保兼容，彻底消除
   dbtest→observe_data 函数级边。
5. **超时用例依赖 10.255.255.1 不可达假设（PR #40 评审 minor 4，记录不改）**：
   `test_timeout_unreachable_host_returns_within_budget` 以 10.255.255.1 为不可达
   地址；在 10.x 可路由的内网环境下该地址语义可能漂移（若可路由则行为
   不再是「超时」而是普通连接拒绝/成功，时间断言语义随之变化）。评审原话
   口径：ubuntu CI 已过；如后续门禁变慢/挂起，优先怀疑此例。未改代码
   （本轮未引入环境探测/标记机制，若未来漂移可改环回地址端口或加
   网络能力探测 skip）。

## 评审处置记录（父代理验收 reviewer findings）

父代理验收结论 OK with notes（门禁独立复跑全绿 + 真实库 15 用例独立复跑
通过；无 blocker/major，4 minor），处置如下（单个新 commit，不改写既有 6 个
提交）：

1. **M2 — trino ×3 口径记录不实（采纳，已修）**：progress.md 取舍 3 与
   status.json 自称「已写入 dbtest 模块注释与 observe-data.md」，但两处实际
   只有泛化「尽力而为」、无 ×3/内部重试/单请求事实（plan risks 2 字面要求
   两处如实写明）。修复：dbtest.py 模块 docstring 超时 bullet 与
   observe-data.md trino 超时单元格均补「单请求口径，HTTP 客户端（urllib3）
   内部重试致不可达主机总耗时可达 ≈timeout×3（默认 10s → 最长 ~30s）」；
   progress.md 取舍 3 与遗留风险 1 同步改为如实表述（记录位置补齐后再
   声称）。
2. **M3 — 跨进程锁用例固定 sleep(3) 的 CI flake 风险（采纳，已修）**：
   `test_duckdb_locked_cross_process_readable_error` 改哨兵同步——holder 子进程
   `duckdb.connect` 成功后 print LOCK_HELD 哨兵行（stderr 合流 stdout 便于崩溃
   诊断），父进程读线程 `readline()` + `join(timeout=60)` deadline 兑底；子进程
   崩溃时读到 traceback 首行/EOF，断言消息直接给出诊断。固定 sleep 消除，
   冷启动重载不再翻车（本机实测该用例由 ~3s 降至 ~1s）。
3. **M4 — TypeError 回退 note 语义失真（采纳，已修）**：原实现在首次
   TypeError 即设「注入失败，实际以无超时连接」，用户非法 connect_args 同样
   抛 TypeError 时误归因超时注入且暗示建连成功。改为两段式：重试前只陈述
   「超时参数 xx 被驱动拒绝，已移除后重试」事实，重试真建连成功后才升级为
   「超时参数 xx 被驱动拒绝，实际以无超时连接」；顺手项 N2：升级后 note 在
   三出口（成功/探测失败/建连失败）行为一致（探测失败出口原本丢 note，已
   补）；N1：`engine = None` 死绑定已删。用例：
   `test_timeout_injection_rejected_falls_back_with_note` 断言改新文案、
   `test_real_driver_bogus_connect_args_readable_failure` 补 note 钉住（含
   「实际以无超时连接」不得出现的反向断言）、新增
   `test_probe_failure_carries_upgraded_timeout_note`（test_dbtest.py 34→35）；
   observe-data.md 行为约定 bullet 同步新文案。
4. **M1 — dbtest↔database.py 函数级循环边（不修，记录）**：父代理裁决见
   遗留风险 4（含指令出处确认、lint-imports 事实纠正、后续下沉 dburl.py
   建议），不改代码。

处置后门禁复跑：`ruff check .` All checks passed、`ruff format --check .` 138
files already formatted、`pytest tests/ -q` **935 passed / 37 skipped**（较交付
基线 934 +1，为 M4 钉住 note 一致性的新增用例，零回退；M3 改造后锁用例
仍过）、`lint-imports` 5 kept 0 broken；uv.lock 未被改写（git status 复核）。

## PR #40 owner 评审处置

owner 对 PR #40 人工评审（1 blocker + 3 minor），处置如下（单个新 commit，
不改写既有历史）：

1. **blocker — GitGuardian 4 处假密码字面量（owner dashboard 已标 ignored，
   tip 仍清理）**：owner 已在 GitGuardian dashboard 将 4 处命中标为 ignored
   （检查转 skipping），但评审指出 PR 正文「测试密码全部运行期生成/环境变量
   传入」表述与实际矛盾，且按仓库既有口径（round9 N1：测试密码不落明文
   字面量）tip 仍需清理。修复（均改运行期 secrets 生成 + f-string 拼接，语义
   不减、断言更强——生成明文/编码形态不得出现在输出）：
   - tests/test_dbtest.py `test_connect_failure_single_line_masked`（模拟
     pymysql Access denied 报错串内假密码字面量）；
   - tests/test_dbtest.py `test_no_plaintext_password_in_exception_path`
     （旧「编码形态/明文形态」假密码对 → secrets 基础串拼 @/: 后 quote 派生编码
     形态，保「双形态兑底脱敏」意图）；
   - tests/test_onboard.py `test_failure_output_masked_with_real_test_connection`
     与 tests/test_onboard_noninteractive.py `test_cli_failure_output_masks_password`
     （同款假密码字面量）。
   另按「扫描器口径存疑以更严格为准」自加清理：PR diff 内（test_dbtest.py
   整文件新增）其余字面量同步运行期化——`test_mysql_normalized_url_and_timeout_injected`
   与 `test_invalid_url_masked_failure` 的 URL 内嵌假密码、
   `test_password_param_backfilled_into_url_object` 的特殊字符假密码、
   `test_ping_reuses_resolve_credential` 的非 ASCII 假密码（往返意图
   保留，基础串运行期生成）。
   同思路 grep 自查（password 键值字面量≥ 6 位 / using password: 字面量 /
   diff 内文件 URL 内嵌字面量）：后两类清零；第一类仅剩 3 处 main 存量
   （test_onboard.py:322、test_postgres_loader.py:332/340 的低熵假密码，均不在
   PR #40 diff 内——git diff main...HEAD 复核，属既有低熵打桩口径豁免范围，
   不扩 scope 修改）。
2. **minor — --test-datasource --password 缺 userinfo 校验（采纳，已修）**：
   cli/onboard.py `onboard_test_datasource_cli` 原注释声称「与
   _apply_add_datasource 同款校验」但只做了「URL 已含密码拒绝」一半。补齐
   P1（PR #39）同口径：make_url 失败转可读报错（mask_password 兑底、不抛
   堆栈）；`make_url(url).username` 为空即拒绝（文案与 _apply_add_datasource
   一致的「URL 不含用户信息(@)…」、打码键用 parsed.password 覆盖预检正则
   失配边缘形态）；注释/docstring 修正。新增矩阵用例
   `test_password_without_userinfo_rejected` + `test_password_with_invalid_url_rejected_readable`；
   docs/specs/cli.md 两处 --password 口径补「URL 需含用户信息 @username」
   （datasource 旗标表行 + --test-datasource Ruling 段，同时了结 PR 正文
   待定项 4，owner 评审明示两条一起改）。
3. **minor — TypeError 重试路径旧 engine 未 dispose（采纳，已修）**：
   dbtest.py `_test_sqlalchemy` 新增 `_dispose_quietly` 兑底（engine 可能因
   create_engine 自身抛错为 None 的防御；dispose 异常不掩盖主错误），三处
   收尾：TypeError 重试前旧 engine 即弃、建连失败出口已构造 engine 即弃
   （顺带覆盖首次 connect 失败/重试二次失败两个原本同样泄漏的路径），与
   `test_engine_and_conn_disposed_after_test` 钉住的「用完即弃」纪律对齐；
   新增 `test_typeerror_at_connect_disposes_old_engine`（TypeError 在 connect()
   阶段抛、engine 已构造的真实形态）+ `test_connect_failure_single_line_masked`
   补 dispose 断言（test_dbtest.py 35→36）。
4. **minor — 10.255.255.1 不可达假设（不修，记录）**：写入遗留风险 5
   （评审原话口径：ubuntu 已过、如后续慢/挂优先怀疑此例），不改代码。

处置后门禁复跑：`ruff check .` All checks passed、`ruff format --check .` 138
files already formatted、`pytest tests/ -q` **945 passed / 37 skipped**（较
942 基线 +3：userinfo/非法 URL 矩阵 2 例 + engine dispose 1 例，零回退）、
`lint-imports` 5 kept 0 broken；uv.lock 未被改写（git status 复核）。

## 提交记录

- `de024f1` feat(dbtest): 连接测试基座 test_connection + DatabaseManager.ping
  （round10 P2）——dbtest.py + database.py ping + test_dbtest.py 32 例
- `23e41c4` feat(onboard): --test-datasource 非交互连接测试入口（只测不落盘，
  round10 P2）——onboard/main 接线 + TestTestDatasource 22 例（commit message
  中「15 例」为笔误，以本记录为准：21 个函数含 8 组参数化共 22 例）
- `8c910a3` feat(onboard): 交互流添加数据源即测连接 + 文档同步（round10 P2）
  ——prompt_datasource_config + TestInteractiveConnectionTest 5 例 +
  cli.md/observe-data.md/README.md/AGENTS.md/skills×3
- `a6c2ba4` test(real-db): 连接测试 wslc 真实库端到端用例（round10 P2）
- `b394941` fix(dbtest): duckdb URL 对象防御分支剥 Windows 盘符首斜杠 +
  真实驱动补测（自测发现，test_dbtest.py 32→34）
- `c99a305` docs(tasks): round10 P2 过程记录与状态（progress.md + status.json，
  后经评审处置 amend 修正用例计数）
- （评审处置提交）`598cfea` fix(dbtest): P2 评审处置——trino 超时口径如实
  记录 + 跨进程锁用例哨兵同步去 flake + TypeError note 语义修正
- （其后父代理操作：`53eb7ff` P1 PR #39 owner 评审处置 + `a1dfaaf` merge 同步
  进 P2，非本任务提交）
- （PR #40 评审处置提交）`2c6ee8a` fix(dbtest): PR #40 owner 评审处置——测试假密码
  运行期化 + --test-datasource userinfo 校验 + engine 即弃兑底
- （父代理验收阶段提交）`c50e83e` docs(tasks): 处置记录假密码字面量脱敏；
  `4be435c` fix(onboard): CodeQL 误报内联抑制（default setup 下不生效，如实
  修正见评审处置补录 3）+ 评审处置补录；另有一条本记录如实修正提交

## 评审处置补录（父代理验收阶段）

1. **GitGuardian 复扫状态**：处置提交 push 后重扫仍报同 4 个旧 incident
   （37231305 / 43950250 / 43950251，状态 Triggered，均在初版提交
   de024f1/23e41c4/8c910a3 内），新提交零新增告警（tip 清理与记录脱敏生效）。
   dashboard 侧忽略一度未反映到重扫结果（同 4 个旧 incident 仍 Triggered），
   经 owner 复核 dashboard 后忽略生效，检查转 skipping；全程新提交零新增告警。
2. **处置记录脱敏**（父代理提交 c50e83e）：progress.md / status.json 中对旧
   假密码字面量的逐字引述改为描述性口径（GitGuardian 会扫 markdown/json，
   防新 commit 复发误报）；记录保留用例名与位置，不再保留字面量值。
3. **CodeQL 新告警误报处置**（父代理提交 4be435c + 本条如实修正）：
   `py/clear-text-logging-sensitive-data`（high，sink=onboard.py
   `onboard_test_datasource_cli::_fail` 的 print）——两条流分别为 --url 与
   parsed.password 经 mask_password 进入报错文案。判定误报依据：两个调用点
   均先经 parse_password_from_url 预检确保 URL 不含密码，再经 mask_password
   双重打码（打码键取 make_url 解析出的 password，覆盖正则失配形态）；
   CodeQL 无法识别自定义 sanitizer；P1 `_apply_add_datasource` 同款文案未报
   因走 raise ValueError 而非 print/logging sink。处置经过（如实）：先加
   `# codeql[py/clear-text-logging-sensitive-data]` 内联抑制注释，push 后
   复扫**未生效**——本仓库 CodeQL 为 GitHub default setup（仅 ci.yml，无
   advanced workflow），不运行 AlertSuppression 查询、不识别内联抑制注释
   （新告警实例 SARIF suppressions=none 佐证）；最终由 owner 在 Code
   scanning 页 dismiss 该告警（false positive），检查转绿。抑制注释与
   _fail docstring 保留作误报依据文档（若仓库迁移 advanced setup 即生效）。
