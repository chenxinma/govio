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

## 实现过程说明

首轮新增负向用例在构造期望内容时先读取已临时删除的资源，得到 FileNotFoundError；调整为先检查 zip
实际条目集合、集合不符即断言失败，再读取期望内容。测试意图未放宽。Git 调用改为 `shutil.which`
解析绝对路径，消除 ruff S607。

## 待完成

从本地实现提交导出真实干净检出，执行新增 distribution 门禁与必要规格检查；成功后补齐提交信息与
最终状态。远端 CI 按任务要求不触发，宿主安装/升级、DSH 安装/卸载与发布不属于本次验收。
