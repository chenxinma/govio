# B3 FRD：分发产物一致性与壳层构建 CI 验收

## 1. 选择依据与目标

来源为 `docs/task-plan.json` backlog B3「CI 扩展：打包产物一致性 + 分发壳层构建校验」，并与
`docs/roadmap.md`「工程化待办」、T1 分发设计、V1 一致性核验记录一致。B3 优先级为中，
验收对象与既有契约已经明确，不需要重定义产品行为。

本轮在独立任务 worktree 实施以下完整范围：

1. 在仅包含已跟踪分发输入的干净检出视图中，实际运行三支打包脚本，核对通用 skills zip、
   pi 扩展、DeepSeek Harness 插件及配套 skills 的产物结构、源文件一致性与重复构建一致性。
2. 核对默认版本与 `pyproject.toml` 一致，并实际运行两个壳包的 `--version` 覆盖路径，
   验证目录名及 `package.json.version` 注入且源文件版本不被修改。
3. 锁定 `govio-skills.zip` 的既有 21 条目契约及确切文件名，包含
   `skills/govio-observe/assets/visualize-relations-schema.json`，排除
   `skills/govio/assets/`；用临时删失自带资源的反向用例证明该门禁会失败。
4. CI 新增独立 `distribution` job：执行上述打包回归，检查 pi TypeScript 语法，在
   `packaging/deepseek` 执行 `npm install --ignore-scripts --no-audit --no-fund` 与
   `npx --no-install tsc -p .`，并核对编译产生的 `lib/` 与入仓产物一致。

## 2. 既有契约与边界

- 6 个 skill 的名称、直接位于 skills 根下的布局、assets 落位和打包排除规则均沿用 T1 §1、
  §4.4 与现行实现，不新增或删除 skill。
- `govio-skills.zip` 不带版本号、路径以 `skills/` 开头，是已有安装与发布契约；版本注入仅适用于
  pi / DeepSeek 两个壳包，不修改 `package_skills.py` 的入口与产物命名。
- pi manifest 必须保留 `extensions/govio-tools.ts`、`skills` 声明与
  `!skills/govio/assets/**` 排除；DeepSeek 保留 `dsh.bundle.patch`、
  `lib/index.js`、`lib/types/index.d.ts` 与 patch 挂载契约。
- pi 的 TypeScript 检查仅为 Node.js 语法校验，不加载宿主、不冒充完整 pi 宿主兼容性测试；
  使用 Node.js 22 的 `--experimental-strip-types --check`，不给 pi 包新增开发依赖。
- DeepSeek 的 `npm install` 只安装既有 `devDependencies`；不提交 `node_modules` 或
  `package-lock.json`，不升级 Python/Node 依赖，不写回业务源码或发版产物。
- 普通 `lint` / 双平台 `test` 门禁保留。新增 CI 验证只增加防线，不跳过必需检查。

## 3. 预期文件

- `tests/test_distribution_ci.py`：真实脚本 subprocess 回归与负向契约测试。
- `.github/workflows/ci.yml`：独立 `distribution` job。
- `docs/specs/README.md`：同步构建与 CI 验收说明。
- `docs/roadmap.md`：回写 B3 实施状态。
- 本目录 `progress.md` / `status.json`：按 `docs/tasks/README.md` 记账。

打包脚本、分发壳层运行时源码、`src/**`、`skills/**`、依赖与 `uv.lock` 均不修改。

## 4. 验收

1. 先记录未修改基线：全量 pytest、ruff check、ruff format --check、lint-imports、
   data-model --check；实施后重跑。
2. 新增测试直接验证既定结构、内容、版本与资源契约，不修改或削弱既有测试。
3. 在临时复制的 DeepSeek 源码上实跑 npm install + strict tsc；正向通过，临时制造语法错误时
   必须非零退出。pi 语法检查同样覆盖正向与临时错误输入。
4. 最终本地提交后，从 HEAD 导出真实干净检出，执行新增测试与构建检查；记录命令与结果。
5. 不 push、不建 PR、不合并、不发布、不升版。任务执行者只写本任务进度与状态，
   `docs/task-plan.json` 仍由编排侧 recorder 统一更新，不重复归档历史任务。

## 5. 未决事项与明确不做

- B4 发版完成口径、B5 可信数据分析首项、B6 触发条件、B7 缺陷归属均不在本轮范围。
- B1 datacompy 1.x 的依赖与结构化输出口径未在本任务重新定义；B2 ruff 升级不启动。
- B8 虽可从 A3/A5 规格收敛波次与删除语义声明，但属行为不变的单点化，本轮不抢占另一
  govio 代码精简 worker 的范围。
- pi 宿主安装、git 子目录源、包更新后的 assets 存续、DSH 实际安装/卸载及 npm 发布契约
  仍是既有待实测事项，B3 的构建门禁不把这些项目写成已验证。
