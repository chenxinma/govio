---
name: govio-meta
description: 知识图谱维护命令组。当需要导入元数据、推荐数据标准、或管理图数据库时触发。包含独立的导入子命令（meta/std/compliance/rel/metric/schema）、graph（图数据库更新/清空）、recommend（数据标准推荐）、import-schema（已配置数据源一步导入，支持 duckdb/mysql/postgres/trino）。
---

# Govio Meta 知识图谱维护

对应 `govio-cli meta` 命令组：各子命令把输入写成 CSV，再由 `graph` 把 CSV 导入图库。

## 硬性约束（优先级最高）

1. **一切操作只通过 `govio-cli` 完成**。未经用户明确授权，禁止读写源数据库——包括 `python -c`、duckdb / sqlalchemy 直连、`ATTACH`、`CREATE SCHEMA`、`CREATE TABLE AS SELECT`、复制或重建库文件等任何形式。确有必要时先说明理由并取得授权。
2. **禁止手写或编辑 `--output` 目录下的 CSV**。CSV 只能由子命令生成；要修正数据就修正输入（JSON / Excel / 源库 schema 参数）后重跑子命令。唯一例外：`meta recommend` 初稿经**人工审阅定稿**后整理出的 `COMPLIES_WITH.csv`（见「数据标准推荐 → 人工定稿」节）——贯标是治理决策，初稿只是机器建议，agent 不得越代审定。
3. **禁止读 govio 源码、git 历史或 `docs/specs` 来反推 CLI 语义**。语义以本 Skill 和 `govio-cli meta <子命令> --help` 为准；两者都没有的，直接问用户。
4. **禁止导入后二次校验**（重算 node_id、用 pandas 复核 CSV、用 `query` 计数比对）。以 CLI stdout 的 `✓ / ✅` 与行数输出为完成依据，**只有报错时才排查**。
5. **无内容即停止**。CLI 报 `❌ 未发现任何表` 时，把错误原文（含它列出的可用 schema）转告用户并停止；不得改名、造临时库或手改 CSV 绕过。
6. **导入结果不上画布**。元数据导入只做文字汇总。源库可能非常庞大，全量展示代价过高；画布展示表结构属于用户主动查询场景（`govio-query`），不在导入流程内。
7. **禁止建 junction / 软链接**。assets 目录与应用目录不一致时，把绝对路径告知用户，由用户自行合并。
8. **先验输入文件类型，再选参数**。`--db` 指向的文件用魔数确认，不靠后缀名猜（`.db` 既可能是 SQLite 也可能是 DuckDB，DuckDB 文件头偏移 8 起是 `DUCK`）：
   `head -c 12 <file> | grep -qa DUCK && echo DUCKDB || echo 非DuckDB`
   不是 DuckDB 文件就不能用 `--source duckdb`；对不上时告知用户并停止，不要自行转库（见约束 1）。

## 标准工作循环

零星内容导入永远是两步：

```
① 有新输入的那个子命令 → 写入 CSV（--output 复用既有 CSV 目录；业务键增量分类/幂等由元数据仓储处理）
② govio-cli meta graph --output <同一目录> --mode update
```

- **只跑本次有新输入的子命令**，不需要走完整 7 步
- `--output` 必须指向既有 CSV 目录（单次一次性导入除外，见下节）：指错目录等于丢掉历史增量
- CSV 目录是子命令之间共享的交付物（`graph` 只认目录里的固定文件名）；增量分类状态由元数据仓储承载（可由 CSV 目录重建），子命令按业务键幂等
- `--mode update` 是增量 upsert，可反复执行（幂等已固化：同批输入重复导入，第二轮校验报告 changes 全为 skipped）

| 本次新增的输入 | 跑哪条 | 产出 CSV |
|---|---|---|
| 元数据库（TDS）/ DuckDB 文件 | `meta meta` | Datasource, PhysicalTable, Col, HAS_COLUMN, OWNS |
| 已配置数据源（duckdb / mysql / postgres / trino） | `meta import-schema` | Datasource, PhysicalTable, Col, HAS_COLUMN, OWNS（一步完成 meta + graph，密码进程内回填，不进 argv/输出） |
| 数据标准（仅 TDS） | `meta std` | Standard |
| 已有贯标关系（仅 TDS） | `meta compliance` | COMPLIES_WITH |
| 表关系 JSON | `meta rel` | RELATES_TO |
| 指标定义 JSON | `meta metric` | Metric, Dimension + 5 种边 |
| 上面任何一项跑完 | `meta graph --mode update` | 图库 + assets |

### 单次导入 DuckDB 元数据（临时 CSV）

只导这一次、不需要后续增量维护时，中间 CSV 写入临时目录，作业完成即清理：

```bash
tmp=$(mktemp -d)
govio-cli meta meta --source duckdb --db /path/to/meta.duckdb --schemas main --datasource mydb --output "$tmp"
govio-cli meta graph --output "$tmp" --mode update
rm -rf "$tmp"
```

- `meta import-schema` 同理：`--output` 指向临时目录，跑完删除
- 作业（meta + graph）成功完成后删除临时目录；失败时先保留供排查，处理完再删
- 后续还要补导增量的场景不要用临时目录，`--output` 仍指向持久 CSV 目录

## Datasource 归属（每次导入都产生 Datasource 节点）

- 任何一次 `meta meta` / `meta import-schema` 都会生成 `Datasource.csv` 与 `OWNS.csv`（Datasource → PhysicalTable 归属边），随 `meta graph` 一并写入图库
- **duckdb（非 TDS 单数据源）**：`--datasource <名>` **必填**，一次运行对应一个 Datasource 节点（`source_type=duckdb`，`filter.schemas` 取 `--schemas`）；另给 `--datasources-file` 时按声明文件校验/合并定义
- **tds**：`--datasources-file` **必填**，一次运行可产出声明文件里全部条目的多个 Datasource 节点；抽取范围 = 各条目 `filter.schemas` 的并集（**不接受 `--schemas`**）
- 声明文件格式可用 `govio-cli meta schema datasource` 查看标准 JSON Schema

## 命名语义（节点名从哪来）

- `full_table_name = <datasource_name>.<schema>.<table>`；节点名与 node_id 都由它决定（node_id = 类型前缀 + SHA256(业务键) 前 8 位，自动生成，无需干预）
- DuckDB 模式 `--schemas` **必填**，必须写源库里真实存在的 schema 名；DuckDB 文件的默认 schema 是 `main`
- 用户给的名字与源库真实 schema 不一致时（如源库 schema 是 `main` 但用户给了 `orders`）：**告知并停止**，请用户确认按哪个 schema 导入。当前版本不支持改名导入，**不得为此改动源库**
- schema 写错或源库为空时，CLI 会失败并列出该库可导入的 schema，直接转告用户即可

## 子命令

| 子命令 | 用途 |
|--------|------|
| `meta meta` | 导入 TDS/DuckDB 元数据（Datasource, PhysicalTable, Col, HAS_COLUMN, OWNS） |
| `meta std` | 导入数据标准（Standard 节点，仅 TDS） |
| `meta compliance` | 导出已有标准关联（COMPLIES_WITH 边，仅 TDS） |
| `meta rel` | 导入表关系（RELATES_TO 边） |
| `meta metric` | 导入指标维度（Metric, Dimension + 5 种边） |
| `meta schema` | 输出标准 JSON Schema（metric / relationship / datasource） |
| `meta graph` | 更新/重建/清空图数据库 + 生成 assets + 校验报告 |
| `meta recommend` | 为非标字段推荐匹配的数据标准（产初稿，需人工定稿，见「数据标准推荐 → 人工定稿」） |
| `meta import-schema` | 从已配置数据源导入元数据到图库（duckdb/mysql/postgres/trino，meta + graph 一步完成） |

## 前置条件

1. 已运行 `govio-cli onboard` 完成初始化（图后端与数据源由 onboard 写入配置；数据源连接可疑时用 `govio-cli onboard --test-datasource --url "<连接URL>"` 验证，只测不落盘）
2. 导入子命令不读任何配置文件，输入全部由 CLI 参数显式给出；只有 `meta graph` 读 `graph` section

### `meta rel` 前置条件与失败语义

- **`--output` 必须指向已含 `PhysicalTable.csv` 与 `Col.csv` 的既有 CSV 目录**（先跑 `meta meta`）；否则 `❌ 需要先导入元数据…` 退出 1
- **表引用必须是全限定名 `<datasource>.<schema>.<table>`**，与 `PhysicalTable.csv` 的 `full_table_name` 一致（例：`chocolate.chocolate.fact_sales`）。`meta schema relationship` 的 pattern 就是这个口径
- **有数据源上下文时优先带 `--datasource <名>`**：作用域下 `schema.table` / 裸 `table` 是**确定性**解析（先试 `<名>.<引用>`，再在该数据源内做后缀唯一匹配），同一目录里多个数据源的同名 `schema.table` 不再歧义；全限定引用与 `--datasource` 矛盾会**直接报错**（「表 X 属于数据源 A，与 --datasource B 不一致」），不静默改用另一数据源的表。取值必须存在于 `--output` 目录的 `Datasource.csv`，否则 `❌ 数据源 'X' 不存在（可用: …）` 退 1
- 不带 `--datasource`：Q1 口径的**全局**唯一后缀补全——缺前缀时按 `full_table_name` 后缀命中唯一才补全（`chocolate.fact_sales` → `chocolate.chocolate.fact_sales`，裸表名 `fact_sales` 同理）：逐条映射走 `logger.info`（CLI 默认不输出），成功时汇总告警会示例最多 3 条映射；补全**只在内存**，不改你的 JSON 文件；**歧义（多候选）或未命中一律不猜**，逐条列出输入名、候选与全限定名指引后**退出非零**——此时改写全限定名，或补上 `--datasource` 重跑
- **关系文件校验失败即退 1**（两种成因：任一表引用无法解析 → 整份文件失败、不部分成功；或 0 条有效关系）：`❌ 关系文件校验失败（存在无法解析的表引用，或没有有效关系），未导出 RELATES_TO.csv` + 原因摘要；**既有 `RELATES_TO.csv` 逐字节不变**（不存在则不创建），不存在“导出 0 个关系也算成功”的假成功口径
- 成功导出 ≥1 条边才会出现 `✓ RELATES_TO 已导出: N 个关系 来自[<file>]`

## 命令速查（最小可运行）

```bash
# 元数据：DuckDB 单数据源（--db/--schemas/--datasource 均必填，同时生成 Datasource 节点与 OWNS 归属）
govio-cli meta meta --source duckdb --db /path/to/meta.duckdb --schemas main \
  --datasource mydb --output ./data/meta

# 元数据：TDS（--datasources-file 必填，抽取范围取其 filter.schemas，不接受 --schemas）
govio-cli meta meta --source tds --kundb "mysql+pymysql://user:pass@host:port/catalog" \
  --workspace-uuid <uuid> --datasources-file ./ref/datasources.json --output ./data/meta

# 数据标准 / 已有贯标关系（仅 TDS；compliance 需 Col.csv 与 Standard.csv 已存在）
govio-cli meta std --kundb "mysql+pymysql://..." --workspace-uuid <uuid> --output ./data/meta
govio-cli meta compliance --kundb "mysql+pymysql://..." --workspace-uuid <uuid> \
  --datasources-file ./ref/datasources.json --output ./data/meta

# 表关系 / 指标维度（--output 必须已含 PhysicalTable.csv 与 Col.csv；表引用写全限定名，见下节）
# 有数据源上下文时推荐带 --datasource：两段式 schema.table / 裸 table 确定性解析
govio-cli meta rel --file ./ref/relationships.json --output ./data/meta --datasource mydb
govio-cli meta metric --file ./ref/metrics.json --output ./data/meta

# 导入图库 + 生成 assets（默认 assets 目录 .agents/skills/govio/assets）
govio-cli meta graph --output ./data/meta --mode update

# 指定 assets 输出目录
govio-cli meta graph --output ./data/meta --assets-dir ./my/assets --mode update

# 数据标准推荐（分析范围取 --datasource 的 filter.schemas；产初稿，需人工定稿，见下节）
govio-cli meta recommend --kundb "mysql+pymysql://..." --datasource mydb \
  --csv-dir ./data/meta --output-dir ./data/meta

# 输出输入文件的标准 JSON Schema（metric / relationship / datasource）
govio-cli meta schema datasource

# 从已配置数据源导入元数据到图库（一步完成 meta + graph，支持 duckdb/mysql/postgres/trino）
govio-cli meta import-schema --datasource mydb --schemas main --output ./data/meta
```

`meta graph --mode`：`update` 增量 MERGE（默认）· `rebuild` 全量重建 · `clear` 只清空不导入。`meta import-schema --mode` 取值相同，但 **`clear` 不清空图库**（已知尖角：直传更新管线走重建分支，清空请用 `meta graph --mode clear`）。`--report <path>` 可改校验报告输出位置（默认 `<output>/import-report.json`）。

### 只刷部分实体（`meta graph --only`）

只补几条边/一类实体时，用 `--only` 避免重导全量（可重复累加）：

```bash
govio-cli meta graph --output ./data/meta --only RELATES_TO
govio-cli meta graph --output ./data/meta --only RELATES_TO --only HAS_COLUMN
```

- **端点须已在现图**：所选边的端点 node_id 必须已在现图，缺失即 `❌ --only 端点校验失败：…`（退出码 1，图零改动、不留垃圾代文件）；不自动导入端点，先不带 `--only` 跑一次全量
- **无法可靠校验也是失败**：若图侧探测不可靠（FalkorDB 版本没把 `:ID(<Label>)` 落为节点属性、`id(n)` 只能给数字内部 id，或图不可查），报的是另一条 `❌ --only 端点校验失败：无法在现图中可靠校验端点 node_id（…），图未做任何改动`（同样退出码 1）——这不是「端点缺失」，先不带 `--only` 全量重建再试
- **与 rebuild / clear 互斥**：`--only` 只能配 `--mode update`（默认），与 `--mode rebuild` / `--mode clear` 互斥报错退出码 1
- **跳过 assets**：`--only` 不重新生成 assets（部分刷写时 assets 反映全量会误导），需要最新 assets 请跑一次完整 `meta graph`

## 数据标准推荐 → 人工定稿（COMPLIES_WITH）

`meta recommend` 只产**推荐初稿**（每 schema 一份 `recommendations_<schema>.csv`），不产定稿边 `COMPLIES_WITH.csv`；贯标是治理决策，必须人工定稿：

1. `meta recommend ...` 得初稿（前两列 `:START_ID(Col)` / `:END_ID(Standard)`，其余为列/表业务键、推荐得分 `recommendation_score`、Top-N 候选 `top_recommendations` 等审阅列）
2. **人工审阅初稿**：删除不确认的行；首选不准但候选可取的，`:END_ID(Standard)` 与 `recommended_standard_id` 两列一起改判（目标 ID 查 `Standard.csv` 的 `:ID(Standard)`，无需自行计算）
3. 仅保留 `:START_ID(Col)` 与 `:END_ID(Standard)` 两列，另存为 `COMPLIES_WITH.csv`，放入 `meta graph` 的 `--output` 目录
4. `govio-cli meta graph --output <同一目录> --mode update` 导入定稿边（校验报告把关 orphan/duplicate）

汇报时把初稿路径与以上定稿指引告知用户，由用户完成审阅定稿环节。

## 首次全量导入

各子命令相互独立，首次建库按依赖顺序执行一遍即可（`meta` 必须最先跑）。依赖顺序为**内核强制**：顺序不符会 `❌ 摄取波次违规: …` 可读报错（指出缺哪个前置 Wave 的什么实体与补救命令），按提示补跑后重试即可，不要绕过：

```
meta → std → compliance → rel → metric → graph
```

| 步骤 | 依赖 |
|------|------|
| `meta` | 无 |
| `std` | 无 |
| `compliance` | Col.csv, Standard.csv |
| `rel` / `metric` | PhysicalTable.csv, Col.csv |
| `graph` | 目录内所有 CSV |

## 结果说明（唯一汇报口径）

以 CLI 输出为准，向用户汇报以下几项，不做额外验证：

- `meta meta` 等子命令：`✓ 元数据已导出: D 个数据源, N 张表, M 个字段` + CSV 目录
- `meta recommend`：各 schema 初稿 `recommendations_<schema>.csv` 路径 + 定稿指引（人审 → `COMPLIES_WITH.csv` → `meta graph`），并原样转述「⚠ 跳过 N 条业务键缺失的推荐行」等提示
- `meta graph`：各 CSV 导入行数、图后端与库文件路径
- `meta graph` / `meta import-schema` 末尾的 **校验报告路径**（`✓ 校验报告已写入: ...`）与校验结果，以及报告落盘位置
- `meta graph` 末尾打印的 **assets 绝对路径**；若与应用读取的 assets 目录不一致，提示用户自行合并
- 失败时：原样转述 `❌` 错误信息与其中的可用 schema 列表，然后停止；遇 `❌ 摄取波次违规` / `❌ 引用完整性违规`（内核校验）：原样转述，并按提示补跑缺失的前置子命令后重试

## 校验报告（import-report.json）

`meta graph` / `meta import-schema` 成功后自动在 `--output` 目录落盘 `import-report.json`（`--report <path>` 可指定别处）：

- **import_counts**：各节点/边类型导入行数（CSV 目录现状）
- **applied**：本次真正交给图 loader 的行数（`nodes` / `edges` 按实体名 + `totals` + `mode`）；`--only` 时只含所选实体；`backend: none` 时为 `null`（原因见 `applied_reason`）
- **graph_state**：写图后对图库**实测**的类型计数（`nodes` / `edges` 按实体名 + `available` / `reason` / `queried_at`）；`available: false` 时看 `reason`，不影响退出码
- **changes**：**仓储视角的会话增量**（新增/更新/跳过/删除，`nodes` / `edges` 按类型 + `totals`）；`skipped` **不等于「未写入图」**——同批输入重复导入的第二轮应为 新增=0 / 更新=0 / 全部跳过（即幂等证据），但本轮仍交给了图 loader，本次真实写入请看 `applied`；deleted 仅源侧事实（表/列/标准）消失时计数，治理决策永不自动删，图中幽灵留 `meta graph --mode rebuild` 清理
- **checks**：`duplicate_node_ids` / `missing_required` / `orphan_edges` 三项校验；`status: fail` 时看 `examples` 定位
- **summary**：`status`（pass/fail）与计数汇总：`checks_total` / `checks_failed` / `changes_totals` / **`applied_totals`**

解读与汇报：

- 向用户汇报时带上报告路径与 `summary.status`；checks 有 fail 时把 `examples` 原样转告用户，不要自行修 CSV（约束 2），修正输入后重跑子命令 + `meta graph`
- 图更新失败时**不会生成报告**（CLI 打印 `❌ ...（未生成校验报告）`）；失败先排查，处理后重跑
- 读取/转述本报告**不算**约束 4 的「导入后二次校验」；除此之外仍禁止自行重算 node_id / pandas 复核 CSV / query 计数比对



## 节点与边类型

**节点**：`PhysicalTable`, `Col`, `Datasource`, `Standard`, `Metric`, `Dimension`

**边**：`HAS_COLUMN`, `OWNS`, `COMPLIES_WITH`, `RELATES_TO`, `USES_TABLE`, `REFERS_COLUMN`, `DERIVED_FROM`, `DIMENSION_USED`, `SUPERSEDES`

## 与其他 Skill 的协作

| 操作 | 关联 Skill |
|------|-----------|
| 查询图数据、查看表结构 | `govio-query` |
| 数据探查、比对 | `govio-observe` |
| EDA 分析 | `govio-eda` |

## 排除场景

以下场景**不要**触发本技能：
- 查询元数据（应用、表、字段）、在画布上展示表结构 → `govio-query`
- 数据探查、比对 → `govio-observe`
- 数据分析 → `govio-eda`
