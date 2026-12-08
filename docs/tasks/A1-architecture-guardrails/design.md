# A1 设计：架构安全网（import-linter 门禁 + ADR + skills↔CLI 契约 golden 测试）

> 需求真源：[FRD.md](FRD.md)。本文记录方案选择与关键决策依据，不重复 FRD 的需求表。
> 约束来源：round8 简报全局约束 + 决策记录 D6/D7。

## 1. import-linter 合约设计

### 1.1 为什么全部用 `forbidden` 合约

import-linter 有三种内建合约：`layers`（分层单向）、`independence`（互不依赖）、`forbidden`（禁边）。
本任务的需求是**按基线锁禁边**而不是理想分层：

- `layers` 要求严格阶梯（上可引下、下不可引上），而 core→graph 是**唯一允许的同级边**，
  阶梯表达不了「三方中只放行一条边」；
- `independence` 禁止列出模块间的**全部**双向边，core↔graph 有存量边，套 independence 直接红；
- `forbidden` 恰好表达「这些边不存在、今后也不许出现」，且语义即 2.2 基线的补集。

五个 `forbidden` 合约（另加两个方向性合约）覆盖 FRD 2.1 的 a/b/c 三组：

| 合约 | source | forbidden | 对应 |
|---|---|---|---|
| observe_data: tools → core 单向 | `govio.observe_data.core` | `govio.observe_data.tools` | a |
| cli 单向依赖 | `govio.core`, `govio.graph`, `govio.metadata`, `govio.observe_data` | `govio.cli` | b |
| core 不引 metadata | `govio.core` | `govio.metadata` | c |
| metadata 不引 core/graph | `govio.metadata` | `govio.core`, `govio.graph` | c |
| graph 不引 core/metadata | `govio.graph` | `govio.core`, `govio.metadata` | c |

### 1.2 间接 import 一并拦截

`forbidden` 合约默认连**间接** import（A→X→B 也算 A 引 B）都拦。这正是「不得引入包间新边」
想要的强度：重构中哪怕经新中间模块绕行也会红。当前基线无任何间接违边（见 FRD 2.2 的实测
边表：core/graph/metadata 之间只有 core→graph 直接边，observe_data.core 只引
observe_data.config/core 内部）。不需要 `allow_indirect_imports`。

### 1.3 模块粒度与基座排除

- source/forbidden 写**包名**（如 `govio.observe_data`），import-linter 自动涵盖其模块与子包，
  `govio.cli.meta` 等子包天然在内；
- 根级共享模块（errors/fsutil/crypto/locks）不列入任何合约的 source/forbidden——它们是基座，
  被各包自由引用；「未来新根级模块不得引入包间新边」是人工纪律（写入 FRD 2.3 与 ADR-001 后果），
  import-linter 无法为尚不存在的模块预锁；
- 合约之间不重叠（source 与 forbidden 无交集），不会出现「自己禁自己」的误报。

### 1.4 依赖与版本

dev 依赖 `import-linter>=2.17,<3`：

- 下限 2.17 = 写作时镜像最新版（2.x 全系支持 `pyproject.toml` 的 `[tool.importlinter]` 配置）；
- 上限 `<3`：合约语义（间接 import 判定、模块涵盖规则）是门禁行为的一部分，跨 major 升级
  须重新评审（同 pyproject 里 datacompy<1.0、ruff<0.16 的锁版理由）；
- 精确版本由 `uv.lock` 钉死；CI 用 `--locked` 安装，上游发版不会让门禁莫名变化。

### 1.5 配置落位

`pyproject.toml` `[tool.importlinter]`（`root_packages = ["govio"]` + `[[tool.importlinter.contracts]]`
×5），与 ruff/pytest 的工具配置同文件同风格；CI/本地一个命令 `uv run lint-imports` 共用该配置。

## 2. CI 第四道门禁的放置

在既有 lint job 内加一个 step（`uv run --no-sync lint-imports`），不动 job 结构：

- **不新开 job**：import 图检查秒级完成，新 job 只是重复 checkout/python/uv 安装；
- **不改 job `name`**：`ruff (check + format)` 若被分支保护按名引用，改名会让 PR 卡死；
  名称陈旧问题留给整合者统一整理（progress.md「待整合者同步」）；
- step 名即门禁名 `lint-imports`，与 `ruff check` / `ruff format --check` / `pytest` 并列可见。

## 3. ADR 组织

- `docs/adr/TEMPLATE.md` 固定五段（标题/状态/背景/决策/后果），状态语义在模板内注明
  （「已接受」= 决策成立且约束后续实现；补记型 ADR 也在正文写明补记性质与生效时点）；
- 文件命名 `ADR-<三位序号>-<kebab 主题>.md`，序号即稳定引用名（ADR-001/002/003）；
- 3 篇均为**历史决策补记**：只固化已发生在代码/spec 里的事实（CSV 协议、代际指针）或将随
  A2 落地的既定方向（exec 移除），不新增任何未拍板决策；素材逐条对应 FRD 3.2 的来源表，
  决策内容不超出素材语义。

## 4. golden 测试架构

### 4.1 执行方式：进程内真实 CLI 入口

沿用 `tests/regression/conftest.py` 的 run_cli 形态（monkeypatch `sys.argv` →
`govio.cli.main.main()`，capsys 收 stdout/stderr，SystemExit 收退出码），但夹具**自包含**
（HOME/USERPROFILE/cwd 隔离、write_config），不 import 回归套件的 conftest——A2 将重排
`tests/regression/` 的 GML 夹具，契约测试必须与那次迁移零耦合。

### 4.2 打桩边界（形状与后端解耦）

| 面 | 手段 | 理由 |
|---|---|---|
| `sql build` | 全真实（纯函数） | 无外部依赖 |
| `sql caliber` | 打桩 `GraphFactory.create` + `read_metric_caliber`（同 tests/test_caliber_cli.py） | 输出形状不依赖图后端；也天然不含 networkx 行为 |
| `query` | 打桩 `govio.cli.query.LadybugGraph`（返回固定列/行） | 锁的是 output_result/`_fail` 的输出契约，不是后端；同时避开 A2 夹具迁移 |
| `observe` | 真实 DuckDB 数据源 + ObserveStore（tmp 隔离） | 形状来自 tools 层真实产物（column_info 等），DuckDB 纯 pip 依赖、CI 双平台已有 |

### 4.3 形状断言的载体

- **JSON Schema golden**（`sql_caliber_results.schema.json` / `observe_envelope.schema.json` /
  `query_result_record.schema.json`）：用运行时已有的 `jsonschema` 校验，字段名/类型/枚举/
  `additionalProperties: false`（键的增删都算形状漂移）声明在 golden 文件里，测试只做校验；
- **正则 golden**（`query_summary_line.pattern`）：摘要行格式一行文本，测试读入编译；
- **逐字节 golden**（`sql_build_basic.sql`）：唯一的内容级 golden，服务 A6 的「逐字节锁定」验收；
- **序列化往返复核**（caliber）：`out == json.dumps(json.loads(out), ensure_ascii=True) + "\n"`，
  把「单行 + ensure_ascii + 默认分隔符」的序列化契约一并锁住。

observe 变体用 schema 的 `$defs` 分名（`envelope_failure`/`load_success`/`memory_load_success`/
`show_success`/`release_success`/`release_all_success`/`chart_success`/`compare_success`），
测试按场景校验对应 `$ref`。

### 4.4 逐字节 vs 形状的决策表

| 输出 | 锁法 | 依据 |
|---|---|---|
| `sql build` SQL 文本 | **逐字节** | 简报条目明说「SQL 文本」；A6 验收要求 golden SQL 逐字节一致，A1 提供该基准 |
| `sql build` 错误文案 | 前缀 + 双路 + 退出码 | 文案含具体错误内容（如 JSON 报错详情），只锁前缀 |
| `sql caliber` 结构 | 形状 schema + 键序 + 序列化往返 | differences 的判定内容属 caliber 语义，不锁值 |
| `observe` 各变体 | 形状 schema | 数据值/行数随夹具，不锁 |
| `query` 摘要行 | 正则 golden | 路径/行数/列名是运行值 |
| `query` JSONL | 记录 schema + 文件级规则 | 同上 |
| `query`/`observe` 失败文案 | 非空 string（envelope）+ 双路 | 文案内容可演进，形状与路由不许变 |

### 4.5 反向验证方案

两处最小突变各打一次：① `src/govio/cli/query.py` 摘要行 `rows:` → `rows=`（摘要行正则红）；
② `src/govio/cli/sql.py` `{"results": ...}` → `{"result": ...}`（caliber schema 红）。
每次只跑对应契约用例确认红，立即还原并全量确认绿；命令与结果记 progress.md。

## 5. 风险与开放问题

- **jsonschema 校验器版本**：`jsonschema>=4.26` 支持 draft 2020-12，golden schema 声明
  `$schema` 为 2020-12；若未来 jsonschema 大版本变更解析行为，golden 需随之复核；
- **`additionalProperties: false` 的强约定**：合法的输出新增键也会红——这是故意的
  （round8 全程输出契约逐字节不变），真要扩契约时必须同步改 golden，变更即评审点；
- **import-linter 对动态 import 的盲区**：`govio/__init__.py` 的 `importlib.import_module`
  惰性映射是字符串变量，静态分析看不到（当前基线也确实无包间动态 import）；若未来有人用
  动态 import 绕边，合约拦不住——与 2.3 的人工纪律一并记入 ADR-001 后果；
- **job 名称陈旧**（`ruff (check + format)` 含 import-linter step）：见 §2，留整合者整理。
