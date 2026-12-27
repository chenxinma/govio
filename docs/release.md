# 发版流程（Release SOP）

govio 的版本发布 = **git tag + GitHub Release（四资产）+ PyPI**。本文件是 v0.7.2 发版过程固化下来的清单，照做即可，末尾附 v0.7.2 的实测记录作为参照。

> PyPI 发布由 **owner 手工执行**（`uv publish`），agent 不代发、本机也不存发布凭据。

## 最近一次发版：v0.9.4（round11）

GitHub Release 已发（tag `v0.9.4` @ `b5bcd0e`，Latest，四资产齐）；实测记录见文末「v0.9.4 实测记录（参照）」。
发版材料归档在 `docs/tasks/round11-release/`（`release-notes-0.9.4-draft.md`、`checklist-0.9.4.md`）。
PyPI `0.9.4` 已发布（owner 手工 `uv publish`，上传 2026-12-27T01:07Z，whl/sdist 哈希与 GitHub 资产逐一相等）。

## 1. 前置检查

```bash
git switch main && git pull --ff-only
gh run list --branch main --limit 3          # CI 必须全绿
uv lock --check                              # lock 与 pyproject 一致
uv run ruff check .                          # All checks passed!
uv run ruff format --check .                 # 0 files would be reformatted
uv run python -m pytest tests/ -q            # 记录基线（v0.7.2 为 482 passed / 18 skipped）
```

版本号一致性（**逐项人工核对**，打包脚本只注入产物、不改源清单与文档）：

| 位置 | 字段 |
|---|---|
| `pyproject.toml` | `project.version` |
| `docs/specs/README.md` | `- **Version**: x.y.z` |
| `packaging/pi/package.json` | `version` |
| `packaging/deepseek/package.json` | `version` |
| `docs/install.md` | `-V` 示例输出、Releases 下载链接、`dist/govio-pi-*`、`dist/govio-dsh-*`、`pi install`/`dsh plugin add` 的版本、`govio-cli ≥` 最低要求 |
| `packaging/pi/README.md`、`packaging/deepseek/README.md` | 同上（安装命令、产物路径、`govio-cli ≥`） |

> `scripts/_packaging_common.py`、`scripts/package_harness_plugin.py` 里「如 0.7.0」是**版本号格式示例**，不要跟着改。

## 2. 打 tag

```bash
git tag v0.7.2 <main-sha>     # 轻量 tag，与既有 v0.7.x 一致（git cat-file -t v0.7.1 → commit）
git push origin v0.7.2
```

## 3. 构建资产（干净树）

> 主树构建的 sdist 会把**未跟踪残留**一起打进去（历史上是 `.delta/` 的 worktree/clone 缓存，2026-12-27 已加入 `.gitignore`；其它未忽略的本地文件同理）。因此发版仍**一律在干净检出构建**：`git clone --depth 1 --branch <tag>`。`dist/`、`/data/` 本就在 `.gitignore`，不受影响；whl/skills.zip 与 sdist 不同，不受未跟踪残留影响。

```bash
rm -f dist/govio-*.whl dist/govio-*.tar.gz dist/govio-skills.zip
uv build
uv run package_skills.py       # → dist/govio-skills.zip
```

**校验 `govio-skills.zip` 条目数与 skills 目录内容一致（v0.9.0 为 **21** = v0.8.x 的 22 − A2 删除的 `govio-query/reference-networkx.md`；skills 内容变更时同步更新此基准），且：

- 含 `skills/govio-observe/assets/visualize-relations-schema.json`（skill 自带资源，`.gitignore` 已加例外放行）
- 不含 `skills/govio/assets/**`（派生数据，由 `govio-cli meta graph` 生成，永不入包）

要严格验证就在**干净 clone** 里重打包并逐条目比 CRC：

```bash
git clone --branch main <repo> /tmp/rel-verify && cd /tmp/rel-verify
python package_skills.py
unzip -v dist/govio-skills.zip | awk 'NR>3 && $8!="" {print $7, $8}' | sort > /tmp/crc_clean.txt
# 与主工作树的同款输出 diff，应完全一致（zip 容器时间戳不同属正常）
```

> 历史坑：干净检出曾只有 **21** 条目 —— `.gitignore` 的宽泛 `assets/` 规则吞掉了上面那个 schema 文件，只有存在本地残留的开发机才打出 22 条目。分发类结论必须在干净检出里验证。（注：v0.9.0 的 21 条目是另一回事——skills 内容变更导致，schema 文件在包内。）

## v0.9.0 实测记录（参照）

- tag `v0.9.0` @ `aadef16`（轻量 tag）；Release 为 **Latest**，`isDraft=false`、`isPrerelease=false`
- 四资产 SHA256：`govio-skills.zip` `c2c98004…`（60,322 B / **21 条目** = 22 − A2 删除的 `govio-query/reference-networkx.md`）、`chocolate.zip` `9b965c35…`（5,802,728 B，与 v0.8.x 相同）、`govio-0.9.0-py3-none-any.whl` `ef3b097e…`（176,537 B）、`govio-0.9.0.tar.gz` `70aa2abc…`（4,056,055 B）
- 下载回验（经代理）：四资产哈希均与本地构建一致，`unzip -t chocolate.zip` 无错
- 构建：延续 v0.8.2 教训——whl/sdist/skills.zip 均在**干净检出**构建（`git clone --branch v0.9.0`）；注意 Windows 下 `python` 可能是 Store 桩（静默 exit 49 不产出），`package_skills.py` 用 venv 解释器执行
- 测试基线：**714 passed / 18 skipped**（较 v0.8.2 的 634+18 新增 80）
- 范围 `v0.8.2...v0.9.0`：round8 A1–A7 架构精简（PR #29）——networkx 后端裁剪 + `meta recommend` 初稿化（两个 breaking 攬一次发版，决策 D1）、graphmodel 单一 schema 源、MetadataRepository + ChangeSet 仓储化（merge.py / import-delta.json 退役）、摄取波次内核强制 + deleted 诚实 diff、B′ 三处重复收敛、import-linter / ADR / golden 契约安全网；另含 PR 评审修复与 Windows 句柄竞争 flake 修复
- 备注：PyPI 待 owner `uv publish dist/govio-0.9.0*`；发布前 `uv tool install govio` 仍装旧版，Release notes 已附 wheel 过渡安装命令

## 4. 四个 Release 资产（缺一不可）

| 资产 | 来源 |
|---|---|
| `govio-x.y.z-py3-none-any.whl` | `uv build` |
| `govio-x.y.z.tar.gz` | `uv build` |
| `govio-skills.zip` | `uv run package_skills.py` |
| `chocolate.zip` | **仓库 `data/chocolate.zip`** —— 被 gitignore、无构建脚本，只能人工带入 Release |

> v0.7.1 的 Release 只挂了 `govio-skills.zip`、缺 `chocolate.zip`，而 `docs/install.md` 的下载链接同时指向两者 → 该链接 404。**发版清单固定为这四个。**

## 5. 发布 GitHub Release

```bash
gh release create v0.7.2 \
  --title "govio 0.7.2 — <一句话摘要>" \
  --notes-file <notes.md> --latest \
  dist/govio-skills.zip dist/govio-0.7.2-py3-none-any.whl dist/govio-0.7.2.tar.gz data/chocolate.zip
```

发布说明建议包含：主线变更（按功能/重构/修复分组）、兼容性声明（CLI 子命令与参数、退出码、输出 JSON 结构、node_id 规则、CSV 格式、assets 契约是否变化）、测试基线、安装步骤、**资产 SHA256 表**、`compare/v0.7.1...v0.7.2` 链接。

## 6. 发布 PyPI（owner 手工）

```bash
uv publish dist/govio-0.7.2*
```

未发布前 `docs/install.md` 的 `uv tool install govio` 仍会装到旧版本 —— 在 Release 说明里注明可改用附带 wheel：

```bash
uv tool install --from govio-0.7.2-py3-none-any.whl govio --compile-bytecode -p 3.13 --force
```

## 7. 发布后验证

```bash
# 资产齐、状态正确
gh release view v0.7.2 --json tagName,isDraft,isPrerelease,assets \
  --jq '{tagName,isDraft,isPrerelease,assets:[.assets[]|{name,size}]}'

# install.md 引用的下载链接实测可用（不要只看状态码，要比哈希）
curl -sIL -o /dev/null -w "%{http_code}\n" \
  https://github.com/chenxinma/govio/releases/download/v0.7.2/govio-skills.zip
curl -sL -C - -o /tmp/choc.zip \
  https://github.com/chenxinma/govio/releases/download/v0.7.2/chocolate.zip
sha256sum /tmp/choc.zip        # 与本地 data/chocolate.zip 比对

# PyPI 版本
curl -s https://pypi.org/pypi/govio/json | jq -r .info.version

# 本地部署刷新
./start.sh && govio-cli -V
```

> 大资产（`chocolate.zip` 5.8MB）从 Release CDN 下载在弱网下可能被截断（曾实测只下到 4,853,004/5,802,728 字节，哈希自然不符），必须 `curl -C -` 续传后重算，别把网络中断误判成资产损坏。
> 本机网络直连 Release CDN 可能直接被重置（v0.8.0 实测 curl exit 56 / HTTP 000），需走代理：`curl --proxy socks5://192.168.71.222:1081 ...`。

## v0.7.2 实测记录（参照）

- tag `v0.7.2` @ `7587048`（轻量 tag）；Release 为 **Latest**，`isDraft=false`、`isPrerelease=false`、`targetCommitish=main`
- 四资产 SHA256：`govio-skills.zip` `2648d574…`（61,621 B / 22 条目）、`chocolate.zip` `9b965c35…`（5,802,728 B / 3 文件）、`govio-0.7.2-py3-none-any.whl` `579ac480…`（137,158 B）、`govio-0.7.2.tar.gz` `a7d005ca…`（4,212,086 B）
- 下载回来的 `govio-skills.zip` 与 `chocolate.zip` 哈希均与本地构建一致；`unzip -t chocolate.zip` 无错
- 构建可复现：`./start.sh` 重跑后 whl / tar.gz / skills.zip 三个哈希与已上传资产**逐一相同**
- 范围 `v0.7.1..v0.7.2`：caliber 增强（sqlparse 分词、has_star 修正、measure-first 降噪）、Phase 3 七项精简、CI 门禁、全仓格式化、datacompy/ruff 版本锁、skills 自带资源修复、版本号统一

## v0.8.0 实测记录（参照）

- tag `v0.8.0` @ `238720e`（轻量 tag）；Release 为 **Latest**，`isDraft=false`、`isPrerelease=false`
- 四资产 SHA256：`govio-skills.zip` `2648d574…`（61,621 B / 22 条目，skills 内容与 v0.7.2 相同）、`chocolate.zip` `9b965c35…`（5,802,728 B，与 v0.7.2 相同）、`govio-0.8.0-py3-none-any.whl` `357441b1…`（145,546 B）、`govio-0.8.0.tar.gz` `ba4910c0…`（4,349,442 B）
- 下载回验（经代理）：`govio-skills.zip` 与 `chocolate.zip` 哈希均与本地构建一致，`unzip -t chocolate.zip` 无错
- 构建可复现：`./start.sh` 重跑后 whl / tar.gz / skills.zip 三个哈希与已上传资产**逐一相同**；`govio-cli -V` → govio 0.8.0
- 测试基线：**552 passed / 18 skipped**（较 v0.7.2 的 482+18 新增 26 个 onboard 非交互用例 + 其余新增）
- 范围 `v0.7.2..v0.8.0`：onboard 非交互图后端配置 `--backend`（X33，含升版与 K2 版本清单同步）、caliber 维度限定条件结构化实质比对（X19-W5a）、uv.lock 入仓 + CI `--locked` + PyPI 默认 index 声明（K8）、发版 SOP 与任务计划记录

## v0.8.1 实测记录（参照）

- tag `v0.8.1` @ `61389dc`（轻量 tag）；Release 为 **Latest**，`isDraft=false`、`isPrerelease=false`
- 四资产 SHA256：`govio-skills.zip` `2648d574…`（61,621 B / 22 条目，与 v0.8.0 相同）、`chocolate.zip` `9b965c35…`（5,802,728 B，与 v0.8.0 相同）、`govio-0.8.1-py3-none-any.whl` `b2fae53c…`（147,812 B）、`govio-0.8.1.tar.gz` `7f91295d…`（4,353,506 B）
- 下载回验（经代理）：`govio-skills.zip` 与 `chocolate.zip` 哈希均与本地构建一致，`unzip -t chocolate.zip` 无错
- 测试基线：**559 passed / 18 skipped**（较 v0.8.0 的 552+18 新增 7 个 CSV 表头/旧库兼容回归断言）
- 范围 `v0.8.0..v0.8.1`：meta rel 边 CSV 表头规范化（空导出脏表头根治 + merge 写盘规范化 + loader 容错重排）、meta graph `--mode update` 旧库缺 `node_id` 属性列兼容（TABLE_INFO 检测 + rebuild 迁移指引）——govio-map X34 可用性 Round 1 两缺陷（PR #26）
- 备注：版本号统一时 `uv lock` 必须以 PyPI 基准生成（`UV_DEFAULT_INDEX=https://pypi.org/simple` + 走代理），本机 aliyun `UV_DEFAULT_INDEX` 会把 lock 全量改写为镜像 URL——提交前 `git diff uv.lock` 只应有版本行

## v0.8.2 实测记录（参照）

- tag `v0.8.2` @ `7cb1ea9`（轻量 tag）；Release 为 **Latest**，`isDraft=false`、`isPrerelease=false`
- 四资产 SHA256：`govio-skills.zip` `2648d574…`（61,621 B / 22 条目，与 v0.8.1 资产字节一致）、`chocolate.zip` `9b965c35…`（5,802,728 B，与 v0.8.1 资产字节一致）、`govio-0.8.2-py3-none-any.whl` `abfa8820…`（160,949 B）、`govio-0.8.2.tar.gz` `2ee34826…`（3,937,250 B）
- 下载回验（经代理）：四资产哈希均与本地构建一致，`unzip -t chocolate.zip` 无错
- 构建可复现：whl 主树/干净检出跨树同哈希；skills.zip 重跑同哈希、与干净检出 CRC 逐条目一致；sdist 同树内容确定（mtime 归一）
- 测试基线：**634 passed / 18 skipped**（较 v0.8.1 的 559+18 新增 75 个用例：并发锁单测、T6 并发/崩溃验收、fsutil 等）
- 范围 `v0.8.1..v0.8.2`：并发锁架构 L0-L1'（读写分离、写者串行化、copy-on-write 代际指针，PR #27）、T6 并发验收测试矩阵 + Windows 句柄竞争修复（fsutil 原子替换/读取退避重试，PR #28）、T6 子进程 stdio UTF-8 固定与崩溃注入击杀竞态加固、CI 双平台矩阵 + Ladybug 原生 OpenSSL 补齐、uv.lock 双源策略（AGENTS.md + `uv.lock.pypi`）
- 备注：sdist 本次以**干净检出**构建为准——主工作树构建会把未跟踪残留（`.delta/` 旧工具目录）与被 `uv run` 隐式 sync 改写成镜像源的 uv.lock 一起打进 sdist，whl/skills.zip 不受此影响；后续可考虑把 `.delta/` 加入 `.gitignore` 或发版统一在干净检出构建。uv.lock 提交纪律已改为双源策略（见 AGENTS.md），本条替代 v0.8.1 备注
- 处置（2026-12-27）：`.delta/` 已加入 `.gitignore`（`chore/gitignore-delta`），主工作树构建的 sdist 不再包含该目录；干净检出仍是发版首选口径，其它未跟踪文件同理需自行清理

## v0.9.1 实测记录（参照）

- tag `v0.9.1` @ `66e9e34`（轻量 tag）；Release 为 **Latest**，`isDraft=false`、`isPrerelease=false`、`targetCommitish=main`
- 四资产 SHA256：`govio-skills.zip` `ebbea03b…`（61,527 B / **21 条目**，含 `visualize-relations-schema.json`、不含 `skills/govio/assets/`）、`chocolate.zip` `9b965c35…`（5,802,728 B，与 v0.9.0 相同）、`govio-0.9.1-py3-none-any.whl` `ca859ad0…`（188,039 B）、`govio-0.9.1.tar.gz` `8b861af0…`（4,098,392 B）
- 下载回验（经代理）：`govio-skills.zip` 与 `chocolate.zip` 哈希均与本地构建一致；GitHub API 资产 digest 四资产全部与本地 SHA256 一致
- 构建：whl/sdist/skills.zip 均在**干净检出**（`git clone --branch v0.9.1`）构建
- 测试基线：**824 passed / 21 skipped**（较 v0.9.0 的 714+18 新增 110+：N1 import-schema 全数据源 36+、N2 observe profile 40+、评审缺测补齐、wslc 真库端到端 3 例）
- 范围 `v0.9.0...v0.9.1`：issue #30 `meta import-schema` 全数据源（PR #34，`govio/dburl.py` scheme 归一单点 + 进程内密码回填 + 凭据纪律）、issue #31 `observe profile` 画像驱动逆向（PR #35，7 类证据 + `explore:` token/confidence）；两个 PR 均经历「初版合并后撤销 → 按评审修复 → 重新提交」，修复含 CodeQL/GitGuardian 安全门全清与 FD 真确性 bug；AGENTS.md「发布与合并纪律」（PR 合并/升版归 owner）
- 备注：PyPI 待 owner `uv publish dist/govio-0.9.1*`；Release notes 已附 wheel 过渡安装命令。初版 PR #32/#33 合并后撤销的历史见 `docs/task-plan.json` round9 与 `52a995e` 恢复提交

## v0.9.3（PyPI-only，无 GitHub Release）

- **0.9.3 仅发布到 PyPI**：`govio-0.9.3-py3-none-any.whl` / `tar.gz` 上传时间 `2026-12-23T12:21Z`（owner 手工 `uv publish`，构建自 round10 P1/P2 合入后的主树）
- **GitHub 侧跳过**：不打 `v0.9.3` tag、不发 v0.9.3 Release（owner 2026-12-27 决定）；GitHub Release 线为 `v0.9.2` → `v0.9.4`
- 仓库侧只落一条**版本同步提交**（`pyproject.toml` + `uv.lock`/`uv.lock.pypi` 双副本 + 版本清单 6 文件），使 git 可追溯 0.9.3 对应提交，并让 `docs/specs/README.md` 的 Version 与 PyPI 对齐
- 内容（round10）：P1 凭据单点化（`crypto.extract_and_encrypt` / `resolve_credential`，运行期改用 SQLAlchemy URL 对象建连、明文密码不进 URL 字符串；`onboard --password` 特殊字符不编码 bug 修复）、P2 连接测试标准化（`src/govio/dbtest.py` 的 `test_connection`、`DatabaseManager.ping`、`onboard --test-datasource` 只测不落盘、交互流添加即测）
- 备注：`v0.9.4` 的 Release note 需把 0.9.3（PyPI-only）这两项一并列出，避免只看 GitHub Release 的用户漏掉

## v0.9.4 实测记录（参照）

- tag `v0.9.4` @ `b5bcd0e`（轻量 tag，`chore(release): 升版 0.9.4`）；Release 为 **Latest**，`isDraft=false`、`isPrerelease=false`、`targetCommitish=main`
- 四资产 SHA256 / 字节：`govio-0.9.4-py3-none-any.whl` `1d29981f…`（220,261 B）、`govio-0.9.4.tar.gz` `e599808b…`（4,227,215 B）、`govio-skills.zip` `d1eda154…`（64,768 B / **21 条目**，含 `skills/govio-observe/assets/visualize-relations-schema.json`、不含 `skills/govio/assets/`）、`chocolate.zip` `b25e53c6…`（5,802,805 B，比 v0.9.1 的 5,802,728 B 略大——样例 `chocolate_relationships.json` / `chocolate_metrics.json` 已对齐三段式并重新打包）
- 下载回验（经代理）：四资产从 Release 下载后 SHA256 与本地构建**逐一相等**；`unzip -t chocolate.zip` 无错；`govio-skills.zip` 21 条目
- 构建：干净检出（`git clone --depth 1 --branch v0.9.4`）内 `uv build` + `uv run package_skills.py`；sdist 抽查无 `data/`、`.venv/`、`.delta/` 残留
- 安装自检：临时 venv `uv pip install govio-0.9.4-py3-none-any.whl` → `govio-cli -V` = `govio 0.9.4`
- 测试基线：**1045 passed / 41 skipped**（round10 基线 945/37；新增 100 个用例，integration 默认 skip）
- 范围 `v0.9.2...v0.9.4`（**跳过 v0.9.3 tag**）：0.9.3 于 2026-12-23 直发 PyPI、无 tag/Release（见上文「v0.9.3（PyPI-only）」），故本区间提交包含 round10 P1/P2、0.9.3 版本同步、round11 Q1–Q4（PR #41/#42/#43/#44 + 收口 PR #45）
- PyPI：`0.9.4` 于 **2026-12-27T01:07Z** 上传（owner 手工 `uv publish`），`files.pythonhosted.org` 下载回验 whl `1d29981f…` / sdist `e599808b…` 与 GitHub Release 资产**逐字节一致**；`uv pip install govio==0.9.4` 后 `govio-cli -V` = `govio 0.9.4`，`meta rel --help` 含 `--datasource`（PyPI 版冒烟通过）
- 备注：Release notes 已把 0.9.3（PyPI-only）的凭据单点化与连接测试标准化并入，避免只看 GitHub Release 的用户漏掉；本机阿里镜像 `UV_DEFAULT_INDEX` 当时尚未同步 0.9.4（`uv pip install govio==0.9.4` 报无该版本），需 `env -u UV_DEFAULT_INDEX --index-url https://pypi.org/simple` 才能直连取版——镜像同步延迟属已知现象
