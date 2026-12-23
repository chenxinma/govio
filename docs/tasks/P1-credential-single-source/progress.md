# P1 进度记录：凭据单点化 + 运行期密码去字符串化（round10 P1）

> 任务：docs/task-plan.json round10 P1。分支 `feat/p1-credential-single-source`，
> 基于 main @ 4661098。凭据纪律全程沿
> docs/tasks/N1-import-schema-all-sources/FRD.md §4（明文密码不进
> argv/stdout/stderr/日志/异常堆栈，报错一律脱敏，无打印回填 URL 的调试输出）。

## 实现过程

1. **通读任务输入**：task-plan.json round10（P1 条目 + owner 5 项决策 + execution
   约定）、N1 FRD §4 凭据纪律、AGENTS.md 风格与 Documentation Sync Rule；
   用 codegraph callers + grep 确认 `reconstruct_url` 调用方仅
   `observe_data/config.py::resolved_url` 与 `cli/meta/commands.py::_resolve_connection_url`
   （均已在本轮改造范围内），`load_config`/`Config` 仅 tests/test_mcp_config.py 在用。
2. **crypto.py 凭据单点**（owner 决策 5）：新增 `extract_and_encrypt(url) -> dict`
   （URL→脱敏+加密，返回 `{"url", "encrypted_password"?}`）与
   `resolve_credential(ds_name, url, encrypted_password) -> (URL 对象, 明文密码|None)`
   （吸收 `_resolve_connection_url` 全部边界：明文密码直用 / 脱敏缺密文可读报错 /
   解密失败可读报错；`make_url` 函数内导入，模块级不新增 sqlalchemy 依赖）；
   删除 `reconstruct_url`（`parse_password_from_url` 保留——提取方向用户输入即字符串）。
3. **observe_data/config.py**：`resolved_url`（正则字符串回填）替换为
   `sqlalchemy_url` 属性，委托 `resolve_credential` 返回 URL 对象（str/repr 自动打码）；
   兼容 `DataSourceConfig(url="mysql://u:p@h/db")` 明文直构；删除 `load_config`/`Config`
   （owner 决策 2，JSON 读取器生产链路零调用）。
4. **observe_data/core/database.py**：`_resolve_sqlalchemy_target` 改 URL 对象进/出
   （scheme 改写用 `url.set(drivername=...)`，mysql→mysql+pymysql /
   postgres(ql)→postgresql+psycopg / trino+http(s)→trino://+http_scheme 语义逐项不变，
   scheme 归一仍复用 `govio.dburl.normalize_scheme`）；`_ensure` 改
   `create_engine(URL 对象, connect_args=...)`，duckdb 分支不动（仍字符串路径），
   异常包装加 `mask_password(str(e), password)` 兜底（驱动/解析报错防泄漏双保险）。
5. **cli/onboard.py**：删除 `_attach_password`（特殊字符密码不编码直接拼 URL 的真 bug）；
   `--password` 独立密码路径改「`parse_password_from_url` 校验 URL 不含密码 →
   `encrypt_value` 独立存储」（URL 原样落盘无密码位，建连时 `URL.set(password=...)`
   回填，percent-encoding 由 SQLAlchemy 处理）；`_encrypt_url_password` 委托
   `extract_and_encrypt`。
6. **cli/config.py**：`_migrate_passwords` 收敛到 `extract_and_encrypt`
   （迁移触发条件、`config.yaml.bak` 备份、不覆盖既有密文的守卫语义均不变）。
7. **cli/meta/**：`_resolve_connection_url` 委托 `resolve_credential`（返回类型
   `(str, str|None)` → `(URL, str|None)`）；`step_meta_export` / `_build_metadata_loader`
   的 db 参数放宽 `str | URL`（import-schema 链传 URL 对象消除「拼回明文 URL 字符串→
   再 make_url 拆解」往返；`meta meta --db` 用户字符串形态逐字节不变，A4 FRD 硬约束）；
   `_build_metadata_loader` 解析成功后的脱敏报错改用 URL 对象字段
   （`render_as_string(hide_password=True)` + `url.password`），make_url 失败分支
   （仅 str 输入可达）保持 `parse_password_from_url` 口径、报错文本逐字不变。
8. **测试**：test_crypto.py 按 reconstruct_url 删除改造并补单点函数用例
   （18→45）；test_mcp_config.py 按 load_config/Config 删除改造并补 sqlalchemy_url
   用例（4→6）；test_observe_multi_db.py 按 URL 对象签名改造并补凭据纪律断言
   （20→23）；test_import_schema_dispatch.py 三个 `_resolve_connection_url` 用例改
   URL 对象断言（42，其余错误分支/泄漏断言用例零改动通过）；test_onboard.py 补
   `TestPasswordRoundTrip`（真实 Fernet 密钥，特殊字符密码 onboard→落盘→observe/
   import-schema 双链往返，23→29）；test_onboard_noninteractive.py fixture 双点位
   打桩；test_real_import_schema.py 补真实库特殊字符密码往返用例（3→4）。
9. **文档同步**：docs/specs/config.md（新增「凭据单点与解析规则」节：两个单点函数 +
   五条解析规则 + 运行期去字符串化）、observe-data.md（config.py 节改述 sqlalchemy_url
   与 load_config/Config 删除；`_resolve_sqlalchemy_target` 签名与 `_ensure` 口径）、
   metadata.md（import-schema 回填改述 resolve_credential + URL 对象、db 参数 str|URL）、
   AGENTS.md File Organization（crypto.py / observe_data/config.py 模块注释）；
   docs/specs/cli.md 两处已删函数引用为**父代理授权的最小越界修正**（见关键取舍 1）。
10. **wslc 真实库验证**：mysql:8 / postgres:17 / trino:483（宿主端口
    13306/15432/18080），`GOVIO_REAL_DB=1` 下 21 个 integration 用例通过，
    用完 `wslc stop + remove` 清理，`wslc list` 无残留。

## 关键取舍

1. **cli.md 最小越界修正（父代理授权）**：P1 删除的 `reconstruct_url` /
   `_attach_password` 被 docs/specs/cli.md 引用（L127 Key Functions 清单、L428
   Credential handling 段），而 cli.md 不在 P1 ownFiles（deliverables 文档清单亦未列，
   属计划疏漏）——与 AGENTS.md Documentation Sync Rule 硬冲突。经 contact_supervisor
   裁决：授权 P1 最小化修正这两处（措辞对齐 extract_and_encrypt / resolve_credential +
   URL 对象口径，不动 cli.md 其他内容），并入文档同步 commit；父代理将在 PR 描述中
   向 owner 标明授权依据（ownFiles 目的是防并行冲突，P1→P2 串行且 P2 基于 P1 分支，
   无冲突风险）。
2. **URL.set(password=...) 与旧正则回填的边缘语义差异（计划 risks 项，已用例锁定）**：
   URL 无密码位但有 encrypted_password 时，旧 `reconstruct_url` 原样返回（密码不回填，
   由连接失败兜底）；新实现 `URL.set(password=...)` 把密码补进 userinfo（更正确，
   且是 `onboard --password` 新落盘形态的必经路径）。`test_resolve_credential_backfills_passwordless_url`
   钉住新语义。
3. **resolve_credential 新增 make_url 失败分支**：旧 `_resolve_connection_url` 不解析
   URL（返回字符串，malformed 留给 `_build_metadata_loader` 报「--db 不是合法的连接
   URL」）；新函数必须返回 URL 对象故提前解析，失败时抛脱敏可读 ValueError
   （from None 断链，防 sqlalchemy 异常消息内嵌明文 URL）。影响面：仅 import-schema /
   observe 链（malformed 配置报错位置提前、文案改为「数据源 'x' 连接 URL 不合法」）；
   `meta meta --db` 链不经 resolve_credential，报错逐字不变（
   `test_malformed_url_error_has_no_cause_chain_and_masks_password` 零改动通过）。
4. **`_resolve_sqlalchemy_target` 签名 str→URL 对象**（deliverable 明确要求
   `url.set(drivername=...)`）：test_observe_multi_db.py 的归一表用例同步改造为
   `make_url` 进 / `render_as_string(hide_password=False)` 断言，九组归一语义逐项不变；
   `engine_calls` 打桩断言改 URL 对象比较，并新增「create_engine 收 URL 对象非字符串」
   直接断言（acceptance 核心）。
5. **DataSourceConfig 无名字段**：`sqlalchemy_url` 调 `resolve_credential("")`
   （匿名报错文案「数据源的 URL 密码已脱敏…」），`DatabaseManager._ensure` 用真实
   数据源名再包一层（`初始化数据源 'x' 失败: …`），可读报错仍带名字；不给 dataclass
   加 name 字段（避免扩 API 面，明文直构既有用法零改动）。
6. **encrypt_value 双点位打桩**：onboard 的 `--password` 独立存储路径用 onboard
   模块级 `encrypt_value` 引用，`extract_and_encrypt` 内部用 crypto 模块级引用——
   test_onboard.py / test_onboard_noninteractive.py 的 cm fixture 同时 patch 两处，
   既有「enc:pw」断言口径不变。
7. **`--password` 落盘形态变化**：旧实现拼接后脱敏（落盘 `user:***@host`），新实现
   URL 原样落盘（`user@host`，无密码位）+ 独立密文。config.yaml 结构不变
   （url + encrypted_password + connect_args，owner 决策 4），读取端 resolve_credential
   对两种历史形态均兼容（含密码位回填 / 无密码位补进 userinfo），既有配置文件无需迁移。
   `test_add_datasource_password_separate` 断言同步更新。
8. **非 ASCII 密码不入真实库用例（驱动限制，非本轮实现问题）**：pymysql 硬编码
   `password.encode("latin1")`，非 ASCII 密码在驱动认证层就无法编码
   （UnicodeEncodeError）。真实库用例覆盖 @ : / # %（正是旧 `_attach_password`
   产出坏 URL 的字符集）；非 ASCII 的 URL 层往返无损由打桩用例锁定
   （test_crypto 参数化往返 + test_onboard TestPasswordRoundTrip，走真实 Fernet +
   SQLAlchemy URL.set，验证到 `url.password` 逐字符相等）。
9. **mask_password 兜底位置**：database.py `_ensure` 异常包装加
   `mask_password(str(e), password)`（URL 对象 str 自动打码为主防护，此为驱动/解析
   异常的双保险）；resolve_credential 与 `_build_metadata_loader` 的 ValueError 文本
   自带脱敏。cli/meta 的 `_report_read_failure`（只带异常类型名不带原文）机制不动。

## 验证结果

- **门禁三连全绿**：`uv run ruff check .`（All checks passed）、
  `uv run ruff format --check .`（135 files already formatted）、
  `uv run pytest tests/`（**873 passed, 22 skipped**，含评审处置补测后计数；skip 均为 GOVIO_REAL_DB 门控的
  integration 用例）；`uv run lint-imports`（**Contracts: 5 kept, 0 broken**，
  crypto.py 的 make_url 函数内导入不破坏基座层契约）。
- **acceptance 逐条**：
  - observe/import-schema 全程无明文密码 URL 字符串进 create_engine：
    `test_create_engine_receives_url_object_not_string` + import-schema 链 loader
    独立参数传参（既有打桩用例零改动通过）；
  - str(engine.url) / URL 解析异常自动脱敏：`test_engine_url_str_auto_masks_password`、
    `test_resolve_credential_malformed_url_masks_and_breaks_chain`；
  - 特殊字符密码往返无损：打桩 `test_resolve_credential_onboard_url_round_trip` /
    `test_resolve_credential_backfills_passwordless_url` /
    `test_observe_special_char_password_round_trip`（@ : / # % 及非 ASCII 六种参数化）、
    `TestPasswordRoundTrip`（真实 Fernet，onboard→落盘→observe/import-schema 双链）；
    真实库 `test_import_schema_and_observe_special_char_password`（mysql:8 建
    @:#/% 密码用户真实认证）；
  - 三个可读报错分支：`test_resolve_credential_masked_without_encrypted_password_errors`、
    `test_resolve_credential_decrypt_failure_errors`（密钥不匹配）、
    `test_resolve_credential_plaintext_url_used_directly`（明文直用）+ CLI 级既有
    分支用例零改动通过；observe 侧
    `test_ensure_masked_url_without_encrypted_password_readable_error`（修复旧
    「静默 *** URL 难解失败」缺陷）；
  - 输出无明文密码：`test_no_plaintext_password_in_stdout_stderr_logs`（既有，零改动
    通过）+ 各往返用例的 str/repr/落盘文件不含密码断言；
  - reconstruct_url/_attach_password/load_config/Config 零调用并删除（grep +
    codegraph callers 复核）；config.yaml 存储格式不变（既有迁移/落盘用例通过）。
- **真实库（wslc，GOVIO_REAL_DB=1）**：
  - `tests/test_real_import_schema.py`：**4 passed**——mysql/postgres/trino 三源
    一步式==两步式（resolve_credential 回填链路）+ 特殊字符密码真实认证往返
    （import-schema 一步式含 ladybug 图库管线 + observe execute_sql）；
  - `tests/test_real_mysql.py` + `test_real_postgres.py` + `test_real_observe.py`：
    **17 passed**（外部容器形态：自建 wslc 容器 + 运行期口令经
    GOVIO_MYSQL_PASSWORD / GOVIO_PG_PASSWORD 传入）；
  - 清理完成：`wslc stop` + `wslc remove`，`wslc list` 无残留。
- **uv.lock 纪律**：全程 `uv run --no-sync`，`git status uv.lock` 干净，两个 commit
  均不含 lock 变更。

## 评审处置记录（父代理验收 reviewer findings）

父代理验收结论 OK with notes（本地门禁全绿 + 真实库 21 用例独立复跑通过），
四项 Finding 处置如下（处置提交见下方提交记录末条）：

1. **major — cli.md:107 `--password` 旗标描述残留旧口径（采纳，已修）**：原文仍是
   已删除 `_attach_password` 的「injected into a password-less URL」口径，与同文件
   Key Functions（P1 已修正处）自相矛盾。改为实况：URL 原样落盘（无密码位）+
   密码独立加密存 `encrypted_password`，建连时经 `crypto.resolve_credential` 的
   `URL.set(password=...)` 回填（percent-encoding 由 SQLAlchemy 处理）。
   **cli.md 授权范围扩展**：P1 首次授权仅覆盖 Key Functions / Credential handling
   两处，本次父代理在验收环节将授权扩展到 L107 与 L292 两行（理由同前：
   Documentation Sync Rule 优先于 ownFiles 边界，P1→P2 串行无并行冲突）。
2. **minor — cli.md:292 `step_meta_export` 的 db_path 描述过时（采纳，已修）**：
   原文「db_path 即 --db 值……是连接串（mysql 等含明文密码）」对 import-schema 链
   已不成立（steps.py 签名已放宽 `str | URL`）。补正为：meta meta 链传用户 --db
   字符串（形态逐字节不变）、import-schema 链传 resolve_credential 回填后的
   URL 对象（明文密码随对象、str/repr 自动打码，不进字符串），与 metadata.md
   「URL scheme 归一与 source 分发」口径对齐。
3. **minor — _migrate_passwords 缺直接覆盖（采纳，已补测）**：tests/test_config_manager.py
   新增 `TestPasswordMigration` 两例（9→11）：明文密码 config.yaml → load() 后
   url 脱敏 + encrypted_password 落盘（真实 Fernet 解密往返一致）+
   `config.yaml.bak` 备份生成且为迁移前原文；已有 encrypted_password 的条目
   不被覆写（含 main 存量守卫语义「已有密文但 URL 含明文 → 整条跳过」的钉住，
   P1 收敛到 extract_and_encrypt 后行为不变）。测试密码运行期生成（GitGuardian）。
4. **nit — crypto.py `_URL_USERINFO_RE` 空用户名失配（不修，记录为遗留风险）**：
   `mask_password` 的 userinfo 段整体打码正则
   `([A-Za-z][A-Za-z0-9+.\-]*://[^/\s:@]+:)([^@/\s]*)` 要求 user 段非空，空用户名
   （如 `mysql://:pw@h/db`）且畸形 URL 形态下该正则失配，兜底打码对该形态失效
   （字面替换层仍覆盖已知密码形态）。**main 存量继承、非本轮 diff 引入**，
   极边缘组合；本轮不改代码。加固方向（留后续轮次）：`_URL_USERINFO_RE`
   user 段改 `[^/\s:@]*` 并补空用户名边界用例。
   （后续注：PR #39 处置轮已在上游入口缓解——onboard --password 的
   userinfo 拒绝消息以 make_url 解析出的 password 作 mask_password 打码键，
   不依赖该正则；正则本身的加固仍留后续轮次。）

## PR #39 owner 评审处置

owner 对 PR #39 人工评审（1 major + 2 minor + 1 nit + 3 缺测），处置如下
（新增量提交，不改写既有历史）：

1. **major — onboard.py `--password` 路径丢失 userinfo 校验（已修）**：P1 删除
   `_attach_password` 时连带丢失其「URL 不含用户信息(@)」校验，
   `onboard --add-datasource x --url "mysql+pymysql://h:3306/db" --password p`
   静默落盘成功。后果（owner SQLAlchemy 2.1.10 实测）：无 username 的 URL 经
   `URL.set(password=...)` 回填后 password 属性保留但 str()/render_as_string()
   静默丢弃——observe 链 pymysql 收 user=None+密码→难解认证失败；
   import-schema 链 common.py `url.username or default_user` 兜到默认 root
   拿用户密码去认证更误导。**修复**：`_apply_add_datasource` 的 --password
   校验块内补 `make_url(url).username` 判空即抛（函数内导入，沿 owner 决策 5），
   文案沿旧口径「URL 不含用户信息(@)，无法通过 --password 嵌入密码: {url}」；
   make_url 解析失败转可读「URL 格式无效…」from None 断链不抛堆栈；两处消息
   均过 mask_password 兜底（打码键用 make_url 解析出的 password，覆盖预检正则
   失配形态如 `mysql://:pw@h` 空用户名带密码，实测消息打码 `:***@` 无泄漏）。
   补用例三例，既有「已含密码拒绝」零回归。
2. **minor — resolve_credential 明文分支返回形态语义变化未钉住（已修）**：
   明文直用分支返回 `url_obj.password`（percent-decoded），旧实现返回
   parse_password_from_url 原样串（配置写 `p%40ss` 旧返 `p%40ss`、新返 `p@ss`）。
   owner 判定方向正确（解码形态才是交给驱动的真密码），按要求钉住：
   test_crypto.py 补 `test_resolve_credential_plaintext_percent_encoded_returns_decoded`
   （断言返回解码形态、不返原样编码串、str 仍自动打码），
   docs/specs/config.md 解析规则 1 注明返回形态为 percent-decoded 明文。
3. **minor — str 链（meta meta --db）报错展示与 main 口径漂移（已修）**：
   P1 把解析成功后的 masked_db 改为 `url.render_as_string(hide_password=True)`
   生成，username/host 含需 percent-encode 字符时（实测例 `u%2ser` →
   重编码 `u%252ser`）「缺少 host」等文案不再与 main 逐字节一致（P1 声称的
   逐字不变只覆盖了 make_url 失败分支）。先 `git show main:...common.py` 比对
   旧行为后按最小改法修复：脱敏展示口径按输入形态二分——str 链
   masked_db/db_password 恢复用 parse_password_from_url（用户原串打码，
   与 main 逐字节对齐），URL 对象链（import-schema）才用对象字段渲染。
   补 `test_missing_host_error_str_input_byte_identical_to_main`（按 main 公式
   逐字节重算断言 + 重编码形态不出现）；test_meta_cli_sources.py 与
   test_import_schema_dispatch.py 零回归。
4. **nit — database.py `_ensure` duckdb 判定不再先经解密（记录不改）**：
   旧版用 resolved_url（先解密 encrypted_password）判定 duckdb，新版直接读
   config.url——带损坏 encrypted_password 的 duckdb 条目旧报解密失败、
   新按文件路径静默正常连接。owner 判定 arguably 更合理（duckdb 本无凭据，
   损坏密文与建连无关），记录为已知变化：docs/specs/observe-data.md
   Constructor 节 duckdb 行一句注记，不改代码。

**缺测补齐（owner 点名三项）**：

- ① onboard --password + 无 userinfo URL（随 Finding 1）：test_onboard.py
  `test_add_datasource_password_without_userinfo_rejected`（无 userinfo 拒绝且
  不落盘 + 空用户名 @ 形态）、`test_add_datasource_password_malformed_url_readable_error`
  （make_url 失败可读报错 + 断链）、`test_add_datasource_password_empty_username_message_masked`
  （消息脱敏）；
- ② _build_metadata_loader 收 URL 对象的错误分支（此前仅真实库 e2e 间接覆盖）：
  test_meta_cli_sources.py `test_build_metadata_loader_url_object_scheme_mismatch`、
  `test_build_metadata_loader_url_object_missing_host_masked`；
- ③ resolve_credential 明文 percent-encoded 直用分支（随 Finding 2）：
  test_crypto.py `test_resolve_credential_plaintext_percent_encoded_returns_decoded`。

门禁复跑（处置后）：ruff check ✓ / ruff format --check ✓（135 files）/
pytest **880 passed, 22 skipped**（873 基线不回退，+7 为本轮新增）/
lint-imports **5 kept, 0 broken**；uv.lock 零改写。cli.md 本轮未动
（owner 评审未要求；main 时代该校验也未写入 cli.md 旗标表，无新增失真）。

## 提交记录

- `f370aef` refactor(credential): 凭据单点化与运行期密码去字符串化（round10 P1）
  ——代码 + 测试
- `8e0a2cb` docs(specs): round10 P1 文档同步——凭据单点与 URL 对象建连口径
  ——config/observe-data/metadata/AGENTS + 授权修正的 cli.md（两处）
- `cb1addc` test(real-db): round10 P1 特殊字符密码真实库往返用例
- `6f9acf5` docs(tasks): round10 P1 过程记录与状态（progress.md + status.json）
- （评审处置提交）docs(specs)+test(config): P1 评审处置——cli.md 旗标/db_path
  口径修正（Finding 1/2，授权扩展）+ TestPasswordMigration 迁移用例
  （Finding 3）+ 本记录（Finding 4 遗留风险）
- （PR #39 评审处置提交）fix(credential): PR #39 owner 评审处置——userinfo
  校验恢复 + str 链文案对齐 main + 返回形态钉住
