# AGENTS.md

Guidelines for AI coding agents working in this repository.

## Project Overview

Govio (Governance + IO) is a data governance knowledge graph platform. It extracts metadata from relational databases, builds graph structures, and provides data standard recommendation via collaborative filtering.

- **Language**: Python 3.13+
- **Package Manager**: uv
- **Build Backend**: hatchling
- **Version**: see `pyproject.toml`

## Documentation Sync Rule

**修改 skills 或功能实现时，必须同步更新 `docs/specs/` 下对应的设计文档。**

具体对应关系：

| 变更内容 | 需同步更新的 spec 文档 |
|---|---|
| CLI 命令、子命令、参数 | `docs/specs/cli.md` |
| 配置格式、配置迁移、加密 | `docs/specs/config.md` |
| 图后端（FalkorDB/Ladybug）、CSV loader | `docs/specs/graph.md` |
| 元数据加载器（TDS/DuckDB/Trino）、推荐器、指标、node_id | `docs/specs/metadata.md` |
| GraphFactory、AssetsGenerator、sql_builder | `docs/specs/core.md` |
| ObserveStore、DatabaseManager、comparator、explorer、chart | `docs/specs/observe-data.md` |
| 节点/边类型、CSV 格式、ID 格式 | `docs/specs/data-model.md` |
| 依赖变更、模块增删、版本变更 | `docs/specs/README.md` |

更新 spec 时保持与实际代码实现一致，不要留下过时的类名、方法签名或功能描述。

## Build/Lint/Test Commands

### Installation

```bash
# Install dependencies
uv sync

# Install with dev dependencies
uv sync --group dev
```

`uv.lock` **已入仓**（以 PyPI 为基准）：CI 用 `uv sync --group dev --locked` 严格按 lock 安装，所以改依赖必须同时跑 `uv lock` 并提交，否则 CI 会直接失败。

**uv.lock 双源策略：本机用阿里镜像源，提交 GitHub 换回 PyPI 标准源。** 本机开发、打包、本地部署直接用阿里云镜像（`UV_DEFAULT_INDEX` 指向镜像，优先级高于 pyproject 默认 index），此场景下 `uv lock` / `uv run`（隐式 sync）/ `uv build` 把 lock 里逐包 registry 改写成 `mirrors.aliyun.com` 属预期行为，无需规避。但**提交 GitHub 前 `uv.lock` 必须换回 PyPI 标准源**（GitHub runner 访问国内镜像慢/不稳，镜像还有同步延迟），用仓库根目录的副本 `uv.lock.pypi`（PyPI 标准 lock，完整 `files.pythonhosted.org` URL + size/upload-time 字段）换回：

```bash
cp uv.lock.pypi uv.lock   # 提交前换回 PyPI 标准源
git diff uv.lock          # 核对 registry 全为 pypi.org / files.pythonhosted.org
```

凡 lock 内容变更（改依赖、升版本号）都要重新生成并刷新副本，`uv.lock` 与 `uv.lock.pypi` 一起提交：

```bash
env -u UV_DEFAULT_INDEX uv lock   # 生成 PyPI 标准 lock（走缓存可加 --offline）
cp uv.lock uv.lock.pypi           # 刷新副本
```

注意：不带 `--no-sync` 的 `uv run`、`uv build`、`./start.sh` 都会随时把 uv.lock 改写回镜像源（实测 start.sh 的 `uv run package_skills.py` 即会）——提交前务必重新 `cp uv.lock.pypi uv.lock` 并复核 `git diff uv.lock`。`pyproject.toml` 显式把 PyPI 设为默认 index 用于压过开发机的用户级镜像配置（`%APPDATA%/uv/uv.toml`、`~/.config/uv/uv.toml`），而环境变量 `UV_DEFAULT_INDEX` 优先级更高（本机即由它切到镜像）；`--frozen/--locked` 只认 lock 里的 registry（实测 `--default-index` 覆盖不了），这是提交必须换回 PyPI 源的根本原因。

### Running Tests

**统一用 `uv run -m pytest`（即 `python -m pytest` 形态），不要用 `uv run pytest`。**
裸 `uv run pytest` 会走脚本入口（`.venv/Scripts/pytest`），本机实测报
`Failed to canonicalize script path` 而无法执行；`-m/--module` 让 uv 以模块方式
调起 pytest，绕开该入口问题。CI 侧不受影响（workflow 里直接 `pytest tests/`）。

```bash
# Run all tests
uv run -m pytest tests/

# 本地不想触发 sync / 不改写 uv.lock（见上文双源策略）时加 --no-sync
uv run --no-sync -m pytest tests/

# Run a single test file
uv run -m pytest tests/test_relationship.py

# Run a specific test
uv run -m pytest tests/test_relationship.py::test_load_json_success

# Run tests with verbose output
uv run -m pytest tests/ -v

# Run tests with coverage
uv run -m pytest tests/ --cov=src/govio
```

> `uv run -m pytest` 会隐式 sync 并把 `uv.lock` 逐包 registry 改写成镜像源（本机预期
> 行为）；提交前仍需 `cp uv.lock.pypi uv.lock` 换回 PyPI 标准源。

### Linting and Formatting

```bash
# Check code with ruff
uv run ruff check src/ tests/

# Format code with ruff
uv run ruff format src/ tests/

# Fix linting issues automatically
uv run ruff check --fix src/ tests/
```

Lint 规则集固定在 `pyproject.toml` 的 `[tool.ruff.lint]`（`uvx ruff check` 与 `uv run ruff check` 结果一致）；中文内容、测试断言、错误边界宽捕获等意图性排除见该配置内注释。

CI（`.github/workflows/ci.yml`）在 push 到 `main` 与每个 PR 上跑三道门禁：`ruff check .`、`ruff format --check .`、`pytest tests/`。提交前请在本地跑同样三条命令；`ruff format --check` 不过就先 `uv run ruff format .`（格式化是纯空白/引号/换行调整，不改语义）。

### Build

```bash
# Build package
uv build

# Build wheel only
uv build --wheel
```

### Local Deploy (full cycle)

完整本地部署流程：清理旧版本 → 构建 → 安装为 uv tool → 打包 skills。

```bash
# 一键执行（等价于 start.sh）
./start.sh

# 或手动执行：

# 1. 清理 dist 下旧版本（避免残留过期包）
rm -f dist/govio-*.whl dist/govio-*.tar.gz dist/govio-skills.zip

# 2. 构建新版本
uv build

# 3. 安装 govio 为 uv tool
WHL=$(ls dist/govio-*.whl | head -1)
uv tool install --from "$WHL" govio --compile-bytecode -p 3.13 --force

# 4. 打包 skills
uv run package_skills.py
```

> **注意**: Windows cmd 下用 `del /Q dist\govio-*.whl dist\govio-*.tar.gz` 替代步骤 1。

### Type Checking

```bash
# Run pyright (if available)
uv run pyright src/
```

### CLI Usage

```bash
govio-cli onboard           # Interactive setup wizard
govio-cli backend            # Show current graph backend
govio-cli query -c "..."     # Knowledge graph query
govio-cli meta meta --source duckdb --db x.duckdb --schemas main --datasource local_duckdb --output ./output   # 导入元数据 -> CSV
govio-cli meta graph --output ./output --mode update  # CSV -> 图库 + assets
govio-cli meta recommend     # Data standard recommendation
govio-cli observe info       # Show datasources + DataFrames
govio-cli observe load ...   # Load DataFrame from DB or memory
govio-cli observe compare ... # Compare two DataFrames
govio-cli observe profile ... # Profile DataFrame evidence (keys/FD/nulls/fanout)
govio-cli observe chart ...   # Generate PNG chart
govio-cli sql build -f query.json  # Assemble metric SQL
```

## 发布与合并纪律（权限边界）

**PR 合并、升版发版只能由 owner（用户）执行；任何 agent（含 subagent）在任何情况下不得自行合并 PR。**

- **agent 职责边界**：实现 → 测试与文档同步（Documentation Sync Rule）→ 自验收（门禁三连 + 按评审逐条核）→ push 任务分支 → 创建 PR → 盯 CI 全绿 → **停下来汇报，等 owner 合并**。
- **仅限 owner 的动作**：`gh pr merge`（任何合并形式）、统一升版落 main（pyproject/uv.lock/版本清单）、tag、GitHub Release、PyPI publish（发版流程见 docs/release.md）。除 owner 明确要求的恢复/计划回写动作外，agent 不直接 push main。**owner 可逐次明确授权 agent 代为执行上述动作**（对话中明示即算授权，agent 需在汇报中标明授权依据）。
- **历史纪律**：agent 不得 force-push main、不得改写已推送历史；撤销已合并内容用恢复提交，或交 owner 处理。
- **PR 合并基点纪律**：开 PR 前先确认任务依赖的前置提交（计划/FRD 等）**已 push 到 main**，否则 merge commit 第一父会落在旧基点上，`git revert -m 1` 类操作会误删前置内容（2026-12-15 实例：本地未 push 的 `2b3f86d` 导致 PR #32 合进旧基点、revert 误删 round9 计划与 FRD）。

## Code Style Guidelines

### Imports

Order imports in three groups, separated by blank lines:

1. Standard library imports (alphabetical)
2. Third-party imports (alphabetical)
3. Local imports (alphabetical)

```python
import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from .database import TDSLoader
from .datasource import DatasourceLoader
```

### Type Hints

Use modern Python 3.13+ type hint syntax:

```python
# Preferred
def load_tables(self, schema_limits: list[str] | None) -> pd.DataFrame:
    ...

# Avoid (old style)
from typing import List, Optional
def load_tables(self, schema_limits: Optional[List[str]]) -> pd.DataFrame:
    ...
```

Use union types with `|` for optional parameters. Use `Any` sparingly.

### Naming Conventions

- **Modules**: snake_case (`recommender.py`, `relationship.py`)
- **Classes**: PascalCase (`StandardRecommender`, `RelationshipLoader`)
- **Functions/Methods**: snake_case (`load_relationships`, `find_k_neighbors`)
- **Private methods**: prefix with underscore (`_preprocess_std_data`, `_validate_inputs`)
- **Constants**: UPPER_SNAKE_CASE (`DEFAULT_WEIGHTS`, `MIN_SIMILARITY`)
- **Properties**: snake_case with `@property` decorator (`PhysicalTable`, `Col`)

### Docstrings

Use Chinese docstrings for Chinese-language projects. Include Args and Returns sections:

```python
def validate_relationship(self, rel: dict[str, Any], index: int) -> bool:
    """验证单个关系的有效性

    Args:
        rel: 关系字典
        index: 关系索引（用于错误消息）

    Returns:
        bool: 是否有效
    """
```

### Classes

- Use `__init__` for initialization with type-annotated parameters
- Use `@property` for computed attributes that don't require parameters
- Use factory functions for complex object creation

```python
class TDSLoader:
    def __init__(self, db: str, workspace_uuid: str, schema_limits: list[str] | None = None) -> None:
        self.engine = create_engine(db)
        self.workspace_uuid = workspace_uuid

    @property
    def PhysicalTable(self) -> pd.DataFrame:
        return self.load_tables()
```

### Error Handling

- Raise descriptive exceptions with context
- Use logging module for warnings (not print statements)
- Validate inputs early in public methods

```python
def _validate_inputs(self):
    if not self.json_path.exists():
        raise FileNotFoundError(f"关系文件不存在: {self.json_path}")

    if self.df_tables.empty:
        raise ValueError("PhysicalTable DataFrame 为空")
```

### Comments

- Write comments in Chinese for this codebase
- Avoid inline comments that restate the obvious
- Use module-level docstrings to explain purpose

### File Encoding

Always specify `encoding="utf-8"` for file reads and writes (Windows locale defaults to cp936, which corrupts Chinese text and breaks cross-platform tests):

```python
# Preferred
path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
path.read_text(encoding="utf-8")

# Avoid (uses locale default encoding)
path.write_text(text)
path.read_text()
```

### File Organization

```
src/govio/
├── __init__.py              # Public exports (FalkorDBGraph, LadybugGraph, main, build_metric_sql)
├── crypto.py                # Credential encryption/decryption + 凭据单点（extract_and_encrypt / resolve_credential，返回 URL 对象）
├── dbtest.py                # 连接测试标准化（test_connection 建连实测 SELECT 1，onboard --test-datasource/交互流/DatabaseManager.ping 复用）
├── dburl.py                 # 数据库连接 URL scheme 归一（剥 +driver）与 source 分发表（基座层共享）
├── errors.py                # 并发锁错误分类（GovioLockError=5 / GovioLockFatal=6）与引擎锁异常转译
├── exprnorm.py              # 表达式归一（canonical_expr / resolve_formula_refs，caliber 与 sql_builder 共用）
├── fsutil.py                # 崩溃安全原子替换/读取（Windows 句柄竞争退避重试）
├── graphmodel.py            # 图元模型单点（6 节点 9 边/CSV 表头/必填校验/分类键；data-model.md 生成 --check）
├── locks.py                 # 跨平台进程级 advisory 锁（msvcrt/fcntl），持有者身份记录
├── metric_rules.py          # 指标语义共享声明（report_ym 强制过滤、type 词汇映射）
├── cli/                     # CLI entry points
│   ├── __init__.py          # main() entry
│   ├── __main__.py
│   ├── config.py            # ConfigManager
│   ├── main.py              # argparse dispatch
│   ├── meta/                # meta command group (package, 按子命令域拆分)
│   │   ├── __init__.py      # re-export meta / cmd_* / step_*_export
│   │   ├── parser.py        # meta() argparse 装配
│   │   ├── commands.py      # 各 cmd_*（参数校验、退出码、步骤编排）
│   │   ├── steps.py         # 各 step_*_export（读源 -> 赋 node_id -> 幂等写 CSV + 影子写仓储）
│   │   ├── graph_ops.py     # 图后端装载 / assets 生成 / 导入校验报告
│   │   ├── common.py        # _build_metadata_loader 与数据源 schema 解析
│   │   └── constants.py     # DEFAULT_ASSETS_DIR 与 --source 映射
│   ├── observe.py           # observe command group
│   ├── onboard.py           # interactive setup wizard
│   ├── query.py             # knowledge graph query
│   ├── sql.py               # sql build / caliber 命令
│   └── std_recommend.py     # data standard recommendation
├── core/                    # Shared core logic
│   ├── __init__.py
│   ├── assets_generator.py  # schema.md, names, metrics_index.md generation
│   ├── graph_factory.py     # GraphFactory (falkordb/ladybug)
│   └── sql_builder.py       # Metric SQL assembly (CTE, atomic/derived)
├── graph/                   # Graph database backends
│   ├── __init__.py          # exports FalkorDBGraph, LadybugGraph
│   ├── falkordb_graph.py
│   ├── falkordb_loader.py   # CSV bulk import/upsert to FalkorDB
│   ├── ladybug_graph.py
│   ├── ladybug_generation.py  # copy-on-write 代际指针（CURRENT 切换 + GC）
│   └── ladybug_loader.py    # CSV bulk import/upsert to Ladybug
├── metadata/                # Metadata loading and processing
│   ├── __init__.py
│   ├── caliber.py           # 口径冲突检测（SQL 事实提取 + 指标声明比对）
│   ├── database.py          # TDSLoader (base: MetadataLoader)
│   ├── datasource.py        # DatasourceLoader (datasource.json declaration)
│   ├── datasource_schema.json  # Datasource declaration JSON Schema
│   ├── duckdb_loader.py     # DuckDBLoader
│   ├── export.py            # make_csv（TDS 元数据导出编排）
│   ├── import_report.py     # 导入校验报告（changes 取自仓储 take_changes）
│   ├── metric.py            # MetricLoader
│   ├── metric_schema.json   # Metric definition JSON Schema
│   ├── mysql_loader.py      # MysqlLoader
│   ├── node_id.py           # Deterministic 10-char string ID generation
│   ├── postgres_loader.py   # PostgresLoader
│   ├── recommend_entry.py   # data_standard_recommend（推荐入口）
│   ├── recommender.py       # StandardRecommender (k-NN)
│   ├── relationship.py      # RelationshipLoader
│   ├── relationship_schema.json  # Relationship definition JSON Schema
│   ├── repository.py        # MetadataRepository + ChangeSet（SQLite 仓储，CSV 降为导出格式）
│   ├── standard.py          # StandardLoader
│   ├── trino_loader.py      # TrinoLoader
│   └── type_parser.py       # 列类型 -> (size, precision, scale) 共享解析
└── observe_data/            # Data observation module
    ├── __init__.py
    ├── config.py            # DataSourceConfig（sqlalchemy_url 属性返回 URL 对象）
    └── core/
        ├── __init__.py
        ├── chart.py          # render_chart (bar/line PNG)
        ├── comparator.py     # TableComparator (datacompy)
        ├── database.py       # DatabaseManager (multi-datasource)
        ├── explorer.py       # RelationExplorer (FK inference, similarity)
        ├── observe_store.py  # ObserveStore (parquet-backed, manifest 原子写 + 锁)
        ├── sql_guard.py      # 用户 SQL 只读防护（白名单）
        └── visualizer.py     # RelationVisualizer (networkx/JSON)
    └── tools/
        ├── __init__.py
        ├── list_dataframes.py
        ├── list_datasources.py
        ├── load_dataframe.py    # load_dataframe, load_from_memory
        ├── release_dataframe.py
        └── visualize_relations.py
```

### Constants and Configuration

Define module-level constants at the top of the file:

```python
DEFAULT_WEIGHTS = {
    'table': 0.20,
    'name': 0.26,
    'comment': 0.22,
    'type': 0.22,
    'numeric': 0.10
}

DEFAULT_K_NEIGHBORS = 5
MIN_SIMILARITY = 0.7
```

### Avoid

- Adding comments that restate code
- Using `print()` for logging (use `logging` module)
- Mutable default arguments
- Bare `except` clauses
- Star imports (`from module import *`)

## Project-Specific Notes

### Entry Points

The package defines a CLI entry point in `pyproject.toml`:

- `govio-cli` -> `govio.cli:main`

Main subcommands: `onboard`, `backend`, `query`, `meta`, `observe`, `sql`

### Environment Variables

Load environment variables using `python-dotenv`:

```python
from dotenv import load_dotenv
import os

load_dotenv()
db = os.getenv("KUNDB_URL", "")
```

### Graph Backends

Govio supports two graph backends:

| Backend | Config Key | Query Language | File Format |
|---|---|---|---|
| FalkorDB | `graph.falkordb` | Cypher | Redis-based |
| Ladybug | `graph.ladybug` | Cypher | `.lbdb` (embedded) |

### Node ID Format

Node IDs are deterministic 10-char strings: `<2-char prefix><SHA256(business_key)[:8]>`. See `src/govio/metadata/node_id.py`.

### Testing

Tests use pytest with fixtures. Place fixtures at module level or in conftest.py:

```python
@pytest.fixture
def sample_tables():
    return pd.DataFrame({
        "full_table_name": ["db.schema.table1"],
    })
```

<!-- CODEGRAPH_START -->
## CodeGraph

In repositories indexed by CodeGraph (a `.codegraph/` directory exists at the repo root), reach for it BEFORE grep/find or reading files when you need to understand or locate code:

- **MCP tool** (when available): `codegraph_explore` answers most code questions in one call — the relevant symbols' verbatim source plus the call paths between them, including dynamic-dispatch hops grep can't follow. Name a file or symbol in the query to read its current line-numbered source. If it's listed but deferred, load it by name via tool search.
- **Shell** (always works): `codegraph explore "<symbol names or question>"` prints the same output.

If there is no `.codegraph/` directory, skip CodeGraph entirely — indexing is the user's decision.
<!-- CODEGRAPH_END -->
