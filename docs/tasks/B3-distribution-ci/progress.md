# B3 progress：分发产物一致性与壳层构建 CI 验收

## 目标与范围

实施 backlog B3，不启动其他 backlog。选择依据与范围见 [FRD.md](FRD.md)。B3 独立实现未修改
运行期业务源码、分发壳层源码、skills、依赖与版本；不 push、不建 PR、不合并到 main、不发布。
初始交付按 `docs/tasks/README.md` 未直接修改 `docs/task-plan.json`；后续任务
`task_7dd0e6a5b32c` 明确授权本轮履行 recorder 职责，因此仅在联合回归通过后回写 B3 记账。

## 已实施内容

1. 新增 `tests/test_distribution_ci.py` 4 个用例：在 Git 已跟踪分发输入的临时干净检出中，
   通过 subprocess 实跑三支打包脚本；核对 zip / pi / DeepSeek 插件 / DSH skills 副本的
   确切文件集合与源内容、默认与覆盖版本注入、源 manifest 不被覆盖版本构建修改、重复构建内容一致；
   临时移除 `govio-observe` 自带 schema 后反向证明 21 条目门禁会失败。
2. `.github/workflows/ci.yml` 保留原 lint 与双平台 test job，新增独立 distribution job：
   执行新增打包回归、Node.js 22 的 pi TS 语法检查、DeepSeek 的 npm install + strict tsc，
   并以 `git diff --exit-code -- packaging/deepseek/lib` 检查编译产物。
3. `docs/specs/README.md` 新增 CI 与分发构建验收说明，`docs/roadmap.md` 仅将原 B3 工程化待办
   改为已完成。新增本任务 FRD/progress/status，未修改或重复归档其他任务。

## 修改文件

- `.github/workflows/ci.yml`
- `tests/test_distribution_ci.py`（新增）
- `docs/specs/README.md`
- `docs/roadmap.md`
- `docs/tasks/B3-distribution-ci/FRD.md` / `progress.md` / `status.json`（新增）
- `docs/task-plan.json`（仅在 `task_7dd0e6a5b32c` 授权下回写 B3 的 recorder 记账）

## 验证记录

### 实施前基线（HEAD `04ac8bc15d4d30dbc361d4bbadbe0fd7f7327705`）

- `uv run --no-sync -m pytest tests/ -q`：**1039 passed, 47 skipped**。
- `uv run --no-sync ruff check .`：通过。
- `uv run --no-sync ruff format --check .`：146 files already formatted。
- `uv run --no-sync lint-imports`：**5 kept, 0 broken**。
- `uv run --no-sync python -m govio.graphmodel --check`：无漂移。
- 原 `uv.lock` 为本机镜像源造成的既有工作区改动；实施未改依赖，随后按 AGENTS 从
  `uv.lock.pypi` 恢复，`git diff -- uv.lock` 为空，registry 仅 pypi.org / files.pythonhosted.org。

### 实施后

- `uv run --no-sync -m pytest tests/test_distribution_ci.py tests/test_package_pi_extension.py tests/test_package_harness_plugin.py -q`：
  **20 passed**。
- `uv run --no-sync -m pytest tests/ -q`：**1043 passed, 47 skipped**；相较基线增加 4 个 B3 用例，
  原有通过/跳过数量未减少。仅有既有 pandas FutureWarning。
- `uv run --no-sync ruff check .`：通过。
- `uv run --no-sync ruff format --check .`：147 files already formatted。
- `uv run --no-sync lint-imports`：**5 kept, 0 broken**。
- `uv run --no-sync python -m govio.graphmodel --check`：无漂移。
- `uvx --from pyright pyright --pythonpath .venv/Scripts/python.exe tests/test_distribution_ci.py`：
  **0 errors, 0 warnings, 0 informations**（临时工具环境，未改项目依赖）。
- `git diff --check`：通过。PyYAML 成功解析 workflow，jobs 为 lint / test / distribution；
  actionlint 本机未安装，未将未执行的检查算作通过。已只读确认 actions/setup-node 的 v7 tag 存在。

### TypeScript 正反验收

在系统临时目录执行 `.delta/b3-validation/validate_ts.py`，不写回项目源码：

- pi 正常源码：`node --experimental-strip-types --check`，exit 0；临时改为错误语法，exit 1。
- DeepSeek：`npm install --ignore-scripts --no-audit --no-fund`，exit 0；
  `npx --no-install tsc -p .`，exit 0。
- 新生成 `lib/index.js`、`lib/types/index.d.ts` 与入仓文件内容一致（Windows CRLF / LF 归一后）。
- 临时向 `src/index.ts` 追加错误语法，strict tsc exit 2，反向证明构建门禁有效。

### Python 包构建

- `env -u UV_DEFAULT_INDEX uv build --out-dir .delta/b3-validation/dist`：成功生成
  `govio-0.9.4-py3-none-any.whl` 与 `govio-0.9.4.tar.gz`；wheel METADATA 版本为 0.9.4。
- 构建产物位于忽略目录，不作为源码提交；构建后恢复并核对 `uv.lock` 无差异。

### 实现提交后的真实干净检出（提交 `4805c861f8aceac88339e6fc888f15c7d44c7370`）

从该提交用 `git clone --no-hardlinks --no-checkout` 建立临时独立 clone，checkout 后无 `.venv`、无
`packaging/pi/skills`，初始 `git status --porcelain` 为空。按本机双源策略在临时 clone 内离线生成
镜像源 lock 并以 `uv sync --group dev --locked --offline` 安装 **83 个包**，随后 `git checkout -- uv.lock`
恢复提交的 PyPI lock，保证待验收源码与提交完全一致；没有把临时 lock 写入任务提交。

临时 clone 内实测：

- `uv run --no-sync python -m pytest tests/test_distribution_ci.py -q`：**4 passed**。
- pi `node --experimental-strip-types --check`：exit 0。
- DeepSeek `npm install --ignore-scripts --no-audit --no-fund` 与 `npx --no-install tsc -p .`：均 exit 0；
  `git diff --exit-code -- packaging/deepseek/lib` 为 0，工作区状态未出现修改。
- 全量 `uv run --no-sync python -m pytest tests/ -q`：**1043 passed, 47 skipped**。
- ruff check 通过、format --check 为 147 files、lint-imports **5 kept, 0 broken**、data-model 无漂移。
- `env -u UV_DEFAULT_INDEX uv build --out-dir dist`：成功生成 0.9.4 wheel 与 sdist。
- 最终 `git status --porcelain` 为空，输出 `FINAL_CLEAN_CHECKOUT_STATUS=clean` /
  `CLEAN_CHECKOUT_VALIDATION=passed`。

### 环境诊断与处置

- 本机 `UV_DEFAULT_INDEX` 为阿里镜像时，裸 `uv lock --check --offline` 报 lock 需要更新；
  `env -u UV_DEFAULT_INDEX uv lock --check --offline`（与 CI PyPI 环境一致）exit 0，证明不是本次
  pyproject/lock 改动。首次直接联网的 PyPI `uv sync --locked` 下载超过 900 秒，已停止本任务自己的
  进程并删除临时目录，未触碰另一 worker 的进程；最终用上述离线缓存完成干净环境验收。
- 一次使用 Windows 全局 `core.autocrlf=true` 的 clone 中，tsc 写出 LF 而使两个 lib 文件被 status
  标为修改，尽管内容比较和 `git diff --exit-code` 已一致。最终 clone 在 checkout 前设置
  `core.autocrlf=false`，与新增 Ubuntu distribution job 的 LF 检出一致，全部通过后工作区干净。
  未改壳层源码或放宽任何断言。

## 固定精简提交整合（task_7dd0e6a5b32c）

- 固定输入：B3 分支 HEAD `201cdf84c0977665eaa5148fcbe6c702d9808876`；精简分支的固定、已验收提交
  `e44ae19797bc9f5505c02269d6975425172d7229`。未读取精简 worktree 的未提交内容。
- 在现有 `chenxinma/govio-next-task` 分支执行 `git merge --no-ff <固定完整哈希>`，生成清晰本地提交
  `3938f41c23a6fee7ca61fd448537b47d3b478ba1`；双亲为 `201cdf84c0977665eaa5148fcbe6c702d9808876`
  与 `e44ae19797bc9f5505c02269d6975425172d7229`，合并基点 `04ac8bc15d4d30dbc361d4bbadbe0fd7f7327705`。
- ort 合并无冲突，保留 B3 打包回归/CI 与精简的 16 个文件（行为不变收敛、characterization 与 specs）。
  在合并提交 3938f41 上，固定精简路径相对 e44ae19、B3 既有路径相对 201cdf8 的 `git diff --exit-code`
  均为 0，两个实现提交均为 HEAD 祖先。

## 联合回归（整合提交 3938f41）

- `uv run --no-sync -m pytest tests/ -q`：**1052 passed, 47 skipped**；既有 pandas FutureWarning 仍在，
  无新增失败。较 B3 独立交付 1043/47 增加固定精简的 9 个新增用例。
- `uv run --no-sync -m pytest tests/test_distribution_ci.py tests/test_package_pi_extension.py tests/test_package_harness_plugin.py -q`：
  **20 passed**。
- 定向运行精简新增 characterization（explorer 空值两例、GraphFactory 必填字段透传、onboard 密码预检三例、
  relationship 两端点就地归一与失败保留）：`uv run --no-sync -m pytest <五个指定节点> -q`，**9 passed**。
- `uv run --no-sync ruff check .`：通过；`uv run --no-sync ruff format --check .`：147 files already formatted；
  `uv run --no-sync lint-imports`：**5 kept, 0 broken**；`uv run --no-sync python -m govio.graphmodel --check`：无漂移。
- `env -u UV_DEFAULT_INDEX uv build --out-dir .delta/b3-integration/dist`：成功生成
  `govio-0.9.4-py3-none-any.whl` 与 `govio-0.9.4.tar.gz`，wheel METADATA 版本正确；构建后恢复 PyPI lock，
  `git diff -- uv.lock` 为空。
- TypeScript 正反验收：pi 正常/临时错误语法 exit 0/1；DeepSeek 既有 devDependencies 的 npm install 与
  strict tsc exit 0，新生成 lib 与入仓构建内容一致，临时错误语法 exit 2。临时目录不写回项目源码。
- workflow YAML 与 task-plan JSON 解析通过，B3/固定精简文件树核对均 exit 0，`git diff --check` 通过。
  actionlint 本机不可用，远端 CI 按任务要求未触发；未安装无关工具，未降低测试标准。

## recorder 记账（2027-01-01T11:54:35+08:00）

- 仅在上列联合回归通过后，按本轮明确授权回写 `docs/task-plan.json`：B3 从 backlog 移入根级 `tasks[]`，
  保留原 title/priority/why，新增 dir、done 状态、summary、files、completedAt、implementation/integration
  提交、baseline 与 evidence；顶层 updatedAt 更新为本次记账时间。
- 必要基线已记录：基点 04ac8bc 的 1039/47 → B3 独立交付 201cdf8 的 1043/47 → 与固定 e44ae19 在
  3938f41 联合回归的 1052/47。
- `docs/tasks/B3-distribution-ci/status.json` 同步为联合验收后的 done 状态与证据。仅记 done，未置 accepted；
  未写或修改 `docs/task-archive.json`，归档计数/批次/时间不变。
- 仅改变 B3 的计划位置与记账内容；B1/B2/B4/B5/B6/B7/B8 原样保留，roadmap 本轮零修改。
- 本轮只整合明确固定的 e44ae19，精简深化仍在进行；后续固定提交需由协调侧再次通知，不把未确定 HEAD
  或尚未完成的深化结果写入本次验收。

## 实现过程说明

首轮新增负向用例在构造期望内容时先读取已临时删除的资源，得到 FileNotFoundError；调整为先检查 zip
实际条目集合、集合不符即断言失败，再读取期望内容。测试意图未放宽。Git 调用改为 `shutil.which`
解析绝对路径，消除 ruff S607。

## 本地分支与交付边界

- 独立 worktree：`D:/Work/orca/workspaces/govio/govio-next-task`；分支仍为 `chenxinma/govio-next-task`。
- B3 实现/初始记账：`4805c861f8aceac88339e6fc888f15c7d44c7370` / `201cdf84c0977665eaa5148fcbe6c702d9808876`；
  固定精简输入：`e44ae19797bc9f5505c02269d6975425172d7229`；本地合并：`3938f41c23a6fee7ca61fd448537b47d3b478ba1`。
- 首轮整合验收以 `e6f5ff7532c178726f6369e74e7c14aaab5b6c11` 为基点；本轮继续整合固定最终精简提交
  `fc602c63fb72f84e4797294c8a12a53a4b9c98e8`。首次记账当时只到固定 `e44ae19`，该历史事实保留；
  当前最终状态以文末「最终整合」与「最终分支与剩余边界」为准。
- 未修改 main 或精简 worktree，未合并到 main、未升版、未发布；没有重复归档历史任务。
- pi 宿主安装/升级、DSH 安装/卸载与 npm 发布仍属既有待实测事项，不记为本次已验证。
- 首轮记账时远端 CI 未触发且 actionlint 不可用；本轮已安装临时 actionlint v1.7.7 并通过检查，
  远端 CI 仍须在创建 PR 后由 GitHub 实际运行，不能提前记为通过。

## 最终整合（task_8b63e512ba78）

- 开工时核对当前 worktree、分支与工作区：`D:/Work/orca/workspaces/govio/govio-next-task`，
  `chenxinma/govio-next-task`，HEAD `e6f5ff7532c178726f6369e74e7c14aaab5b6c11`，
  `git status --porcelain=v1` 为空。只读核对精简 worktree 分支
  `chenxinma/govio-slim-code` 的 HEAD 为固定完整哈希
  `fc602c63fb72f84e4797294c8a12a53a4b9c98e8` 且工作区为空；未修改该分支或工作区。
- 执行 `git merge --no-ff fc602c63fb72f84e4797294c8a12a53a4b9c98e8 -m 'merge: 整合最终精简提交 fc602c6 与 B3 分发门禁'`，
  ort 合并无文本冲突、无额外行为修改。生成最终代码整合提交
  **`9a95f361f24e28b90843701f28235310a75d88b6`**，双亲为
  `e6f5ff7532c178726f6369e74e7c14aaab5b6c11` 与
  `fc602c63fb72f84e4797294c8a12a53a4b9c98e8`。
- 内容核验：`git merge-tree --write-tree e6f5ff7532c178726f6369e74e7c14aaab5b6c11 fc602c63fb72f84e4797294c8a12a53a4b9c98e8`
  与 `HEAD^{tree}` 均为 `49152d4145343212c03876cb50228476b15898ab`；`4805c86`、
  `e44ae19797bc9f5505c02269d6975425172d7229` 与 `fc602c63fb72f84e4797294c8a12a53a4b9c98e8` 均为 HEAD 祖先。
  `04ac8bc..fc602c6` 的全部精简变更路径在整合树中与 fc602c6 逐字节一致；B3 的 CI、
  `test_distribution_ci.py`、FRD、specs README 与 roadmap 保持原实现内容。任务计划、本 progress/status
  仅按 recorder 要求更新，不把这些必要记账误判为精简内容缺失。

## 最终联合回归（整合提交 9a95f361）

- `uv run --no-sync python -m pytest tests/ -q --tb=short -ra`：**1063 passed, 47 skipped, 11 warnings**。
  较首次联合 1052/47 增加第二轮精简的 11 个测试实例；47 个 skip 条件不变（真实数据库、FalkorDB
  与未入仓样例数据），没有新增 skip。既有 pandas `fillna` FutureWarning 保留，未记为已修复。
- B3 打包与既有壳层打包：`uv run --no-sync python -m pytest tests/test_distribution_ci.py tests/test_package_pi_extension.py tests/test_package_harness_plugin.py -q`，**20 passed**。
- 第一轮精简 characterization 精确运行 explorer 空值两例、GraphFactory 必填字段透传、onboard 密码预检三例、
  relationship 两端点就地归一与失败保留：**9 passed**。第二轮运行 `test_metric_edge_contracts.py`
  与 DuckDB/MySQL/PostgreSQL/Trino 四个新增 frame-contract 节点：**11 passed**。另跑两轮影响面回归，
  分别为 **162 passed / 1 skipped** 与 **175 passed**。
- `uv run --no-sync ruff check .` 通过；`ruff format --check .` 为 **148 files already formatted**；
  `lint-imports` 为 **5 kept, 0 broken**（73 files、151 dependencies）；`python -m govio.graphmodel --check`
  无漂移。`git diff --check`、workflow YAML 与 task-plan JSON 解析通过。
- `env -u UV_DEFAULT_INDEX uv lock --check --offline` 为 0，`uv.lock` 与 `uv.lock.pypi` 无差异，registry 仍为
  `pypi.org` / `files.pythonhosted.org`。B3 `tests/test_distribution_ci.py` 的 Pyright 定向检查为
  **0 errors, 0 warnings, 0 informations**。

### 干净检出、wheel/sdist 与 TypeScript

- 从本地主仓按完整哈希 `9a95f361f24e28b90843701f28235310a75d88b6` 建立临时独立干净检出，
  设置 `core.autocrlf=false`，初始无 `.venv`、无 `packaging/pi/skills`，`git status --porcelain` 为空。
  按本机双源策略在临时检出内离线生成镜像 lock 并以 `uv sync --group dev --locked --offline`
  安装 83 个包，随后 `git checkout -- uv.lock` 恢复提交的 PyPI lock；临时 lock 未进入任务分支。
- 干净检出实测：分发测试 **4 passed**；完整 `pytest tests/` 为 **1063 passed, 47 skipped, 12 warnings**
  （额外一个既有测试源码转义警告，与当前主工作树缓存状态有关，不改源码）；Ruff check、format 148、
  import-linter 5/0、data-model 与 `uv build` wheel/sdist 均通过，最终 `git status --porcelain` 为空。
  Ladybug 原生后端补齐 OpenSSL 后验证通过，未降低或跳过原有用例。
- 当前整合树与干净检出均生成 `govio-0.9.4-py3-none-any.whl` 和 `govio-0.9.4.tar.gz`。wheel METADATA
  版本为 0.9.4，包含 `_remap_metric_edges` 与 `steps.py` 共享调用；sdist 包含最终 specs。
  wheel 与 sdist 分别在临时独立 venv 中安装锁定的 runtime 依赖（72 包）与产物本身，版本、关键导入及
  `govio-cli --help` 冒烟均 exit 0；未安装为全局工具、未发布、未提交构建物。
- 使用临时安装的 Node **v22.24.0** 做正反验收：pi 正常/错误语法 exit **0/1**；DeepSeek
  `npm install --ignore-scripts --no-audit --no-fund` exit 0，strict tsc 正常/错误语法 exit **0/2**，
  新生成 `lib/index.js`、`lib/types/index.d.ts` 与入仓内容一致。系统 Node v24.16.0 的正常/反向检查也通过。
- workflow 的 jobs 确认为 `lint / test / distribution`；本地 `actionlint` v1.7.7 对
  `.github/workflows/ci.yml` 检查 exit 0。未创建远端 CI 运行，不以本地实跑代替远端结果。

### 环境限制与既有诊断

- AGENTS.md 没有本地 Linux/WSL 强制门禁；B3 的本地必需验收是打包脚本、干净检出、TypeScript 与 CI 命令实跑，
  Ubuntu distribution 及 Ubuntu/Windows test 矩阵由远端 CI 执行。因此 Linux 属于附加环境补验，而非本次
  必须取得本地通过的门禁。两次 WSL 干净检出尝试均因 PyPI 依赖下载/提取超时未完成（首次 pandas，后续
  duckdb/pyarrow/polars/scipy；命令分别在 530.7 秒网络错误和 1800 秒超时后停止）。不再无限重试，不宣称
  Linux 全量或干净检出通过；PR 创建后以 GitHub 实际 Linux/Windows checks 为准。
- 全仓 `uvx --from pyright pyright --pythonpath .venv/Scripts/python.exe src/` 为 **145 errors, 13 warnings**，
  exit 1，不能记为通过。同命令在 `04ac8bc` 为 147/13、在 fc602c6 为 145/13；当前与 fc602c6 的逐文件诊断计数一致，
  比 04ac8bc 少 2 个错误，未由本次整合新增全仓诊断。保留为既有类型债务，不以扩大忽略范围或改行为换取通过。
- 全量 pytest 的 47 个条件 skip 未以真实外部库验证；pi 宿主安装/升级、DSH 实际安装/卸载及 npm 发布仍未实测。

## 生产精简数字与仓库总量口径

生产精简累计数字直接来自精简 worker 最终报告
`C:/Users/Administrator/AppData/Local/Temp/govio-slim-code-task_461d3e860761/report.md`，不是把整合树重新包装成精简结果：

- 报告同口径从 `04ac8bc` 到最终 `fc602c6`，生产 Python 物理行 **15,746 → 15,612（-134）**，审计 SLOC
  **10,412 → 10,313（-99）**，函数复杂度合计 **2,483 → 2,455（-28）**；第二轮本身生产物理行
  **15,697 → 15,612（-85）**。
- 同一报告明确仓库总物理行 **81,891 → 82,468（+577）**，原因是测试 **+691**、文档 **+20**，其他分类不变。
  因而不能宣称“仓库总行数下降”或“整体代码量过大疑问已解决”。
- 在整合提交 `9a95f361` 上复用报告的分析脚本，整合树总物理行为 **83,106**，测试 **22,530 / 111 文件**，
  一般文档 **20,180**，任务计划/文档 **8,584**，生产 Python **15,612**。这个数字包含 B3 与两轮精简，且本次
  必要记账还会继续增加任务文档行数；它用于如实披露整合树总量，不覆盖上述“生产精简数字来自精简报告”的来源。
- **govio-map 不属于本分支**：未修改其分支或 worktree，未把它纳入整合、验收或上述 govio 生产精简累计数字。

## 最终 recorder 记账（2027-01-01T13:24:22+08:00）

- 仅在上述最终联合回归完成后，按 `docs/tasks/README.md` 与本任务明确授权，只更新 `docs/task-plan.json` 的
  B3 条目及顶层 `updatedAt`，并同步本目录 status/progress。新增 `verificationBaseline`、首轮/最终整合
  提交与回归基线、两轮 characterization、干净检出、构建、TypeScript、树核验及环境边界证据。
- B3 状态保持 **done**，未置 `accepted`；未修改其他 backlog、round、archivedTaskCount/Ids、
  `docs/task-archive.json` 或 `docs/roadmap.md`，未重复归档历史任务。
- 最终代码整合与联合回归 HEAD：**`9a95f361f24e28b90843701f28235310a75d88b6`**；整合 tree：
  `49152d4145343212c03876cb50228476b15898ab`。必要记账独立本地提交，最终分支/recorder HEAD 以本轮
  `worker_done` 与 PR 正文的实际 SHA 为准。

## 最终整合 HEAD 与最终复验（2027-01-01T13:30:08+08:00）

- **最终整合 HEAD 为 `197cfde0420630208a0a81678e0d5a6e13e25ae6`**（`docs(plan): recorder 回写最终精简整合与联合验收`）。
  该提交包含完整代码、测试、spec 与 B3 task-plan/status/progress 必要记账，因此它是本文所称“最终整合 HEAD”；
  `9a95f361f24e28b90843701f28235310a75d88b6` 仍是最终代码合并与联合回归基线，二者用途不同。
- 在 `197cfde0420630208a0a81678e0d5a6e13e25ae6` 的同一内容上再次执行全量回归：
  `uv run --no-sync python -m pytest tests/ -q --tb=short -ra` 为 **1063 passed, 47 skipped, 11 warnings**；
  Ruff check、format 148、import-linter 5/0、data-model、PyPI lock check 与 `git diff --check` 均通过。
- 本段所在提交只回写上述精确最终整合 SHA 与复验结果，不改变代码、测试、spec、task-plan/status 或验收结论。
  Git 提交不能在自身内容中预知自身 SHA，因此最终分支/报告 HEAD 的精确值由本轮 `worker_done` 与 PR 正文报告，
  不用“最终 HEAD 以汇报为准”掩盖此处已经确定的最终整合 HEAD。

## 最终分支与剩余边界

- 分支仍为 `chenxinma/govio-next-task`，worktree 仍为 `D:/Work/orca/workspaces/govio/govio-next-task`。
- 固定精简输入依次为 `e44ae19797bc9f5505c02269d6975425172d7229` 与
  `fc602c63fb72f84e4797294c8a12a53a4b9c98e8`；首次本地合并为
  `3938f41c23a6fee7ca61fd448537b47d3b478ba1`，最终代码整合 HEAD 为
  `9a95f361f24e28b90843701f28235310a75d88b6`。生产行为未作额外修改。
- 负责人后续明确授权：最终回归与必要记账完成、工作区干净后，仅推送当前功能分支并用 `gh pr create`
  创建到 `chenxinma/govio` 的 `main` PR；不推送 main、不合并/批准 PR、不自行 request changes、不发布。
- 剩余事项：PR 创建后的首轮 CI 结果与未解决审查线程见下一节；Linux 本地附加补验因 PyPI 下载超时未完成；
  47 个真实库/样例数据条件 skip、pi 宿主与 DSH 安装/发布契约仍未实测；全仓 pyright 145/13 为既有类型债务；
  精简报告列出的兼容/产品裁决项（如 `_type_similarity`、老 `make_csv`、跨方言 builder、Ladybug 写路径）均未擅自实施。

## PR #47 Windows cp1252 修复（task_ecde43b3b4cf，2027-01-01T14:19:28+08:00）

- 原 PR #47 head 为 `25dbe004a202918a8c1bce06de833197a3dab993`，OPEN、MERGEABLE、UNSTABLE。首轮远端检查中
  ruff、Ubuntu pytest、distribution、CodeQL、GitGuardian 已通过，仅 Windows pytest job
  `164416036084` 失败：
  https://github.com/chenxinma/govio/actions/runs/53095367318/job/164416036084 。
  两个失败均为 `tests/test_distribution_ci.py` 的真实打包用例
  `test_clean_checkout_builds_all_distribution_artifacts` 与
  `test_skills_zip_contract_detects_missing_observe_resource`。
- 共同根因已按日志确认：GitHub Windows runner 的 stdout 为 cp1252，`package_skills.py` 打印
  `✓`（U+2713）时抛出 `UnicodeEncodeError: 'charmap' codec can't encode character '\\u2713'`。
  `_run_packager` 的 `encoding="utf-8"` 只决定父进程读取管道的方式，不能设置子进程 stdout 编码；本地既有
  `PYTHONIOENCODING=utf-8` 环境因此未暴露。
- 修复前在 `25dbe004a202918a8c1bce06de833197a3dab993` 的独立干净检出中，以
  `PYTHONIOENCODING=cp1252 PYTHONUTF8=0` 运行上述两个真实节点，得到 **2 failed**，均在 `✓` 输出处出现同一异常。
  修复后在相同强制环境下为 **2 passed**；完整分发 CI 与既有壳层打包三文件在该环境下为 **21 passed**。
- 修复提交为 `cac2d91e20ed3c15c9053f8b6a67f8e7b6cb4346`，仅修改 `tests/test_distribution_ci.py`：
  `_run_packager` 在继承环境中显式设置 `PYTHONIOENCODING=utf-8`、`PYTHONUTF8=1`；新增
  `test_cp1252_stdout_keeps_real_packaging_tests_working`，先以 cp1252 直接运行真实 `package_skills.py`
  并断言原 `UnicodeEncodeError`/U+2713 与生产 print 文字仍存在，再在 cp1252 stdout 环境下实际重跑上述两个真实节点。
  新回归为完整文件带来一个用例，删除/跳过/放宽断言均未使用。
- 行为影响仅为测试子进程标准流编码；未修改 `package_skills.py`、另外两支打包脚本、skills 或任何生产源码。
  生产脚本的输出文字、打包行为、默认/覆盖版本及 21 条目 zip 正反契约不变。强制 cp1252 直接运行生产脚本仍报原异常，
  证明没有修改输出或吞异常掩盖问题。
- 修复后本地全量 `pytest tests/` 为 **1064 passed, 47 skipped, 11 warnings**；相关打包测试（含新回归）为
  **21 passed**；两轮 characterization 合计 **20 passed**。Ruff check、format 148、import-linter 5/0、
  data-model、PyPI lock check、`git diff --check` 均通过。适用 `uv build` 生成 0.9.4 wheel/sdist，
  Node v22.24.0 的 pi/DeepSeek TypeScript 正反检查通过。
- 同一 `chenxinma/govio-next-task` 分支继续更新 PR #47，不创建新 PR、不合并或批准。新提交推送后的 head、
  远端 CI 首轮状态与未解决审查线程以 PR #47 的 `gh pr view` 及交付报告为准，不预先宣称远端复跑成功。
