# 0.9.4 发版核对清单（round11）

> 状态：**待发**。round11 已全部落 main（PR #41 / #45）。升版、打 tag、GitHub Release、PyPI publish 均归 owner；本清单供 owner 逐项勾选。
> 草稿 Release note 见同目录 `release-notes-0.9.4-draft.md`；发版 SOP 见 `docs/release.md`。

## 0. 前置

- [ ] `git checkout main && git pull --ff-only`；`git status` 干净（**不要带本地镜像源 `uv.lock`**）
- [ ] `pyproject.toml` 版本仍为 `0.9.3`（升版前基线）
- [ ] 门禁三连本地复跑：`uv run --no-sync ruff check .`、`uv run --no-sync ruff format --check .`、`uv run --no-sync -m pytest tests/ -q` → 期望 **1045 passed / 41 skipped**
- [ ] 真机 integration（可选，本机有 wslc 时）：`GOVIO_REAL_FALKORDB=1` + `falkordb:latest@16379`、`GOVIO_REAL_DB=1` + mysql/postgres/trino 容器，跑 `tests/test_real_*.py`
- [ ] CI（PR #45）8 项全绿已确认

## 1. 升版 0.9.4（9 文件，参照 0.9.2 的 `chore(release)` 提交）

```bash
sed -i 's/0\.9\.3/0.9.4/g' pyproject.toml docs/install.md docs/specs/README.md \
  packaging/pi/README.md packaging/pi/package.json \
  packaging/deepseek/README.md packaging/deepseek/package.json

# lock 以 PyPI 标准源生成（不要继承本机 UV_DEFAULT_INDEX 的阿里镜像）
env -u UV_DEFAULT_INDEX uv lock --offline
git diff uv.lock            # 期望：仅 govio 版本行
grep -c "mirrors.aliyun.com" uv.lock uv.lock.pypi   # 必须 0 / 0
cp uv.lock uv.lock.pypi     # 双副本
```

- [ ] `pyproject.toml` = `0.9.4`
- [ ] `docs/specs/README.md` 的 `**Version**: 0.9.4`
- [ ] `docs/install.md` 12 处版本引用（`govio 0.9.4`、Release 下载链接 `v0.9.4`、`dist/govio-pi-0.9.4` 等）
- [ ] `packaging/pi/{README.md,package.json}`、`packaging/deepseek/{README.md,package.json}`
- [ ] `uv.lock` / `uv.lock.pypi` 仅 govio 版本行变化，registry 全 `files.pythonhosted.org`
- [ ] 提交：`chore(release): 升版 0.9.4（round11 Q1–Q4；K2 版本清单 + uv.lock 双副本同步）`

## 2. 构建四资产（干净检出）

- [ ] `git clone --branch v0.9.4 <repo> /tmp/rel-0.9.4`（避免主树未跟踪残留进 sdist）
- [ ] `uv build` → `govio-0.9.4-py3-none-any.whl` + `govio-0.9.4.tar.gz`
- [ ] `uv run package_skills.py` → `govio-skills.zip`（核对条目数：round10 为 21 条目，本轮 skills 新增 govio-meta/query 说明应仍为 21，逐条目比对）
- [ ] `chocolate.zip` 沿用 `data/chocolate.zip`（本轮已同步 `chocolate_relationships.json` / `chocolate_metrics.json` 的三段式版本；**须重打包**，因为样例内容变了）
- [ ] 四资产齐：`govio-0.9.4-py3-none-any.whl`、`govio-0.9.4.tar.gz`、`govio-skills.zip`、`chocolate.zip`

## 3. tag + GitHub Release

- [ ] `git tag v0.9.4 && git push origin v0.9.4`（轻量 tag，与历史一致）
- [ ] Release 标题/说明用 `release-notes-0.9.4-draft.md`（**务必含「0.9.3（PyPI-only）」两节**，避免 GitHub 用户漏掉凭据单点化与连接测试）
- [ ] `isLatest=true`、`isDraft=false`、`isPrerelease=false`、`targetCommitish=main`
- [ ] 上传四资产

## 4. PyPI

- [ ] `uv publish dist/govio-0.9.4*`
- [ ] 验证：`curl -s https://pypi.org/pypi/govio/json | jq '.info.version'` → `0.9.4`

## 5. 发布后验证

- [ ] `docs/release.md` 补「v0.9.4 实测记录（参照）」段：tag/commit、四资产 SHA256 与字节数、下载回验（哈希比对，不只看状态码）、测试基线、范围 `v0.9.2...v0.9.4`（注明 0.9.3 PyPI-only 不在此区间）
- [ ] `docs/install.md` 引用的下载链接实测可下载且哈希一致
- [ ] 本地部署刷新：`./start.sh` 或 `uv tool install --from dist/govio-0.9.4-py3-none-any.whl govio --force`，`govio-cli -V` = 0.9.4
- [ ] 清理分支：`feat/q1-meta-rel-strict`、`feat/q2-graph-report-honest`、`feat/q3-query-error-concise`、`feat/q4-meta-rel-datasource`（内容已全在 main）

## 6. round11 遗留（可选后续）

- FalkorDB 真机用例仅本机跑过（`GOVIO_REAL_FALKORDB=1` 未进 CI）；若要把 wslc falkordb 纳入 CI，需要 runner 里有容器权限
- `import_counts` / `checks` 仍取仓储快照（既有语义）；跨目录对账读 `applied` + `graph_state`
- `--only` 端点门在「本轮同时选中节点标签与其新边」时仍要求端点已在现图（严格侧，已在 `cli.md` 写明）

## 执行记录（2026-12-27 完成）

- 升版提交 `b5bcd0e`（9 文件）；tag `v0.9.4` @ `b5bcd0e`；GitHub Release 已发（Latest、四资产、`targetCommitish=main`）
- 四资产 SHA256：whl `1d29981f…`（220,261 B）、sdist `e599808b…`（4,227,215 B）、skills.zip `d1eda154…`（64,768 B / 21 条目）、chocolate.zip `b25e53c6…`（5,802,805 B）
- 下载回验：GitHub Release 与 PyPI `files.pythonhosted.org` 两路下载的 whl/sdist 与本机构建**逐字节一致**
- PyPI 发布：`2026-12-27T01:07Z`（owner 手工），`latest=0.9.4`；PyPI 版 `govio-cli -V` = `govio 0.9.4`、`meta rel --help` 含 `--datasource`
- 文档：`docs/release.md` 已补「v0.9.4 实测记录（参照）」（`c9a5de0`），并把「待发版本」块改为「最近一次发版」
- 分支清理：`feat/q1..q4` 四个远端 + 本地分支已删除（内容全在 main）
- 本机镜像源延迟：发布当时 `UV_DEFAULT_INDEX`（阿里镜像）尚未同步 0.9.4，直连需 `env -u UV_DEFAULT_INDEX --index-url https://pypi.org/simple`
