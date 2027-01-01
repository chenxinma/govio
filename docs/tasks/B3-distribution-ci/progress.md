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
- 本提交仅补 B3 recorder 记账与整合验收记录；最终 HEAD 以本轮交付汇报为准。
- 未修改 main 或精简 worktree，未 push、未建 PR、未合并到 main、未升版、未发布；没有重复归档历史任务。
- 当前整合仅到固定 e44ae19，精简深化仍在进行，后续固定提交需协调侧再次通知。pi 宿主安装/升级、
  DSH 安装/卸载与 npm 发布仍属既有待实测事项，不记为本次已验证。
- 远端 CI 按任务要求未触发，actionlint 本机不可用；workflow 已通过 PyYAML 解析、命令逐项实跑与
  setup-node v7 tag 只读核对。
