# B3 progress：分发产物一致性与壳层构建 CI 验收

## 目标与范围

实施 backlog B3，不启动其他 backlog。选择依据与范围见 [FRD.md](FRD.md)。运行期业务源码、分发
壳层源码、skills、依赖与版本均不修改；不 push、不建 PR、不合并、不发布，也不直接修改
`docs/task-plan.json`（按 `docs/tasks/README.md` 留给编排侧 recorder）。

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

## 实现过程说明

首轮新增负向用例在构造期望内容时先读取已临时删除的资源，得到 FileNotFoundError；调整为先检查 zip
实际条目集合、集合不符即断言失败，再读取期望内容。测试意图未放宽。Git 调用改为 `shutil.which`
解析绝对路径，消除 ruff S607。

## 本地分支与交付边界

- 独立 worktree：`D:/Work/orca/workspaces/govio/govio-next-task`。
- 分支：`chenxinma/govio-next-task`；创建时基点与本地 main 均为 `04ac8bc15d4d30dbc361d4bbadbe0fd7f7327705`。
- 实现提交：`4805c861f8aceac88339e6fc888f15c7d44c7370`（`test(ci): 扩展分发产物与壳层构建验收（B3）`）。
- 本提交仅补最终验收记录与 `status.json=done`；最终 HEAD 以交付汇报为准。
- 未 push、未建 PR、未合并、未升版、未发布、未改 `docs/task-plan.json`；没有重复归档历史任务。
- 远端 CI 按任务要求未触发，actionlint 本机不可用；workflow 已通过 PyYAML 解析、命令逐项实跑与
  setup-node v7 tag 只读核对。pi 宿主安装/升级、DSH 安装/卸载与 npm 发布仍属既有待实测事项，
  不记为本次已验证；B3 的构建与契约范围已完成。
