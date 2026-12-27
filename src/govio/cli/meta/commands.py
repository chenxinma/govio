"""子命令处理函数（cmd_*）—— 参数校验、退出码与步骤编排

约定（docs/specs/cli.md）：失败 → 结构化错误写 stderr 并 `sys.exit(1)`；
成功（含空结果）→ 退出码 0。真正的数据动作都在 `steps.py` / `graph_ops.py`。
"""

import argparse
import sys
from pathlib import Path
from typing import Any

import duckdb
import psycopg
import pymysql.err
import sqlalchemy.exc
import trino.exceptions
from sqlalchemy.engine import URL

from govio.crypto import parse_password_from_url, resolve_credential
from govio.dburl import normalize_scheme, scheme_to_source
from govio.graphmodel import edge_csv_files, node_csv_files

from ..config import ConfigManager
from .common import _describe_duckdb_schemas, _resolve_datasource_schemas
from .constants import (
    DEFAULT_ASSETS_DIR,
    SCHEMA_HINTS,
    SOURCE_LABELS,
    SOURCE_URL_SCHEMES,
)
from .graph_ops import (
    _clear_graph,
    _generate_assets,
    _update_graph,
    _write_import_report,
)
from .steps import (
    step_compliance_export,
    step_meta_export,
    step_metric_export,
    step_rel_export,
    step_std_export,
)

# 驱动/网络类异常（连接失败）；其余异常按内部缺陷处理（PR #32 评审风险 5：
# 不把 AttributeError 等内部缺陷误报成「请检查网络/账号配置」）
_CONNECTION_ERRORS: tuple[type[BaseException], ...] = (
    OSError,  # ConnectionRefusedError / TimeoutError 等网络层异常
    duckdb.Error,
    pymysql.err.Error,
    psycopg.Error,
    sqlalchemy.exc.SQLAlchemyError,
    trino.exceptions.Error,
)


def _report_read_failure(target: str, exc: Exception) -> None:
    """读取元数据失败的一行式报错（统一错误口径 + 凭据纪律）。

    只带异常类型名与分类提示，不携带 str(exc)：异常消息可能内嵌未脱敏的连接
    URL（含密码/密文），即使经 mask_password 清洗，静态分析也无法证明覆盖所有
    编码形态（PR #32 评审风险 1/2/5 的处置依据，见同名任务 progress.md）。
    驱动/网络异常提示检查网络/账号；其余按内部缺陷处理（保留类型名供定位）。

    Args:
        target: 脱敏展示目标（如 数据源名 + 脱敏 URL），不得含明文密码
        exc: 捕获的异常（只取类型名，不取消息）
    """
    err_name = type(exc).__name__
    if isinstance(exc, _CONNECTION_ERRORS):
        print(
            f"❌ 读取元数据失败: {target}（{err_name}）；请检查网络/账号配置",
            file=sys.stderr,
        )
    else:
        print(
            f"❌ 读取元数据内部错误: {target}"
            f"（{err_name}，非连接失败，疑似内部缺陷，可附此信息上报）",
            file=sys.stderr,
        )


def cmd_meta(args: argparse.Namespace) -> None:
    """meta meta — 导入元数据（TDS/DuckDB/MySQL/PostgreSQL/Trino，Datasource, PhysicalTable, Col, HAS_COLUMN, OWNS）"""
    source = args.source
    db_path = args.db or ""
    # 报错消息只用脱敏展示名（连接串可能含明文密码，不进任何输出）
    db_display = parse_password_from_url(db_path)[0] if db_path else ""
    schemas = [s.strip() for s in args.schemas.split(",")] if args.schemas else []
    schemas = [s for s in schemas if s]
    output = Path(args.output) if args.output else Path("./output")
    kundb = args.kundb or ""
    workspace_uuid = args.workspace_uuid or ""
    datasource_name = args.datasource or ""
    datasource_file = args.datasources_file or ""

    if source == "tds":
        # TDS 抽取范围由声明文件 filter.schemas 决定，不接受 --schemas
        missing = []
        if not kundb:
            missing.append("--kundb")
        if not workspace_uuid:
            missing.append("--workspace-uuid")
        if not datasource_file:
            missing.append("--datasources-file")
        if missing:
            print(f"❌ TDS 模式需要指定: {', '.join(missing)}", file=sys.stderr)
            sys.exit(1)
    else:
        # 非 TDS 模式过滤由 CLI --schemas 执行：省略会静默导出 0 张表
        label = SOURCE_LABELS.get(source, source)
        db_desc = "文件路径" if source == "duckdb" else "连接 URL"
        if not db_path:
            print(f"❌ {label} 模式需要指定 --db（{db_desc}）", file=sys.stderr)
            sys.exit(1)
        if not datasource_name:
            print(f"❌ {label} 模式需要指定 --datasource", file=sys.stderr)
            sys.exit(1)
        if not schemas:
            hint = SCHEMA_HINTS.get(source)
            tail = f"；{hint}" if hint else ""
            print(
                f"❌ 需要指定 --schemas（源库 schema 名，逗号分隔{tail}）",
                file=sys.stderr,
            )
            if source == "duckdb":
                print(f"\n📖 {db_display} 中可导入的 schema:", file=sys.stderr)
                print(f"   {_describe_duckdb_schemas(db_path)}", file=sys.stderr)
            sys.exit(1)

    try:
        result = step_meta_export(
            output,
            source=source,
            db_path=db_path,
            db_display=db_display,
            schemas=schemas,
            datasource_name=datasource_name,
            datasource_file=datasource_file,
            kundb=kundb,
            workspace_uuid=workspace_uuid,
        )
    except Exception as e:
        # 一行式报错（统一错误口径）：任何路径都不打未脱敏 URL 的全栈
        # （PR #32 评审风险 3，处置见 _report_read_failure docstring）
        _report_read_failure(db_display or SOURCE_LABELS.get(source, source), e)
        sys.exit(1)
    if result is None:
        sys.exit(1)


def cmd_rel(args: argparse.Namespace) -> None:
    """meta rel — 导入表关系（RELATES_TO 边）"""
    if not args.file:
        print("❌ 需要指定 --file", file=sys.stderr)
        sys.exit(1)

    output = Path(args.output) if args.output else Path("./output")
    # --datasource 可选：未给时行为与 Q1 一致（全局唯一后缀补全）；旧调用方的
    # Namespace 可能没有该属性，用 getattr 保持向后兼容
    datasource = getattr(args, "datasource", None) or None
    if not step_rel_export(output, args.file, datasource=datasource):
        sys.exit(1)


def cmd_std(args: argparse.Namespace) -> None:
    """meta std — 导入数据标准（Standard 节点）"""
    if not args.kundb:
        print("❌ 需要指定 --kundb", file=sys.stderr)
        sys.exit(1)

    output = Path(args.output) if args.output else Path("./output")
    step_std_export(output, args.kundb, args.workspace_uuid)


def cmd_compliance(args: argparse.Namespace) -> None:
    """meta compliance — 从 TDS 导出已有标准-字段关联（COMPLIES_WITH 边）"""
    if not args.kundb:
        print("❌ 需要指定 --kundb", file=sys.stderr)
        sys.exit(1)

    output = Path(args.output) if args.output else Path("./output")
    step_compliance_export(
        output, args.kundb, args.workspace_uuid, args.datasources_file
    )


def cmd_metric(args: argparse.Namespace) -> None:
    """meta metric — 导入指标维度定义（Metric, Dimension + 边）"""
    if not args.file:
        print("❌ 需要指定 --file", file=sys.stderr)
        sys.exit(1)

    output = Path(args.output) if args.output else Path("./output")
    if not step_metric_export(output, args.file):
        sys.exit(1)


def _only_entities(raw: list[str] | None, graph_mode: str) -> list[str] | None:
    """解析 `--only`：逗号分隔（可重复旗标累加）、去重保序，互斥与取值校验。

    取值限定 graphmodel 实体标签全集（`node_csv_files()` / `edge_csv_files()`），
    未知标签或与全量语义模式（rebuild/clear）同用时 stderr 报错并退出码 1。

    Args:
        raw: argparse `--only` 累加的原值列表（每项可含逗号）
        graph_mode: graph 更新模式（update / rebuild / clear）

    Returns:
        选中的实体名列表（按命令行出现序）；未指定 `--only` 返回 None
    """
    if not raw:
        return None
    known = [*node_csv_files().values(), *edge_csv_files().values()]
    selected: list[str] = []
    unknown: list[str] = []
    for chunk in raw:
        for raw_name in chunk.split(","):
            name = raw_name.strip()
            if not name:
                continue
            if name not in known:
                if name not in unknown:
                    unknown.append(name)
                continue
            if name not in selected:
                selected.append(name)
    if graph_mode != "update":
        print(
            f"❌ --only 与 --mode {graph_mode} 互斥"
            f"（{graph_mode} 是全量语义，不能只刷部分实体）；"
            "请去掉 --only 或改用 --mode update",
            file=sys.stderr,
        )
        sys.exit(1)
    if unknown:
        print(
            f"❌ 未知实体: {', '.join(unknown)}；可用实体: {', '.join(known)}",
            file=sys.stderr,
        )
        sys.exit(1)
    if not selected:
        print(
            "❌ --only 未指定实体（逗号分隔的节点标签/边类型，如 RELATES_TO,HAS_COLUMN）",
            file=sys.stderr,
        )
        sys.exit(1)
    return selected


def cmd_graph(args: argparse.Namespace) -> None:
    """meta graph — 更新/重建/清空图数据库 + 生成 assets"""
    output = Path(args.output) if args.output else Path("./output")
    graph_mode = args.mode if hasattr(args, "mode") and args.mode else "update"
    assets_dir = Path(args.assets_dir) if args.assets_dir else DEFAULT_ASSETS_DIR
    only = _only_entities(getattr(args, "only", None), graph_mode)

    if graph_mode == "clear":
        _clear_graph(
            lock_wait=getattr(args, "wait", None),
            lock_fail_fast=getattr(args, "fail_fast", False),
        )
        print("\n✅ graph 清空完成！")
        return

    if not output.exists():
        print(f"❌ 输出目录不存在: {output}", file=sys.stderr)
        sys.exit(1)

    report_state: dict[str, Any] = {}
    if not _update_graph(
        output,
        graph_mode,
        lock_wait=getattr(args, "wait", None),
        lock_fail_fast=getattr(args, "fail_fast", False),
        only=only,
        report_state=report_state,
    ):
        print("❌ graph 更新失败（未生成校验报告）", file=sys.stderr)
        sys.exit(1)
    if only:
        # 部分刷写不重生成 assets：assets 反映全量图，只刷部分时重生成会误导
        print(
            "提示: --only 只刷新所选实体，未重新生成 assets；"
            "需要最新 assets 时请不带 --only 跑一次完整 meta graph"
        )
    else:
        _generate_assets(assets_dir)
    _write_import_report(
        output,
        graph_mode,
        getattr(args, "report", None),
        only=only,
        graph_state=report_state.get("graph_state"),
    )

    print("\n✅ graph 更新完成！")


def cmd_recommend(args: argparse.Namespace) -> None:
    """meta recommend — 数据标准推荐"""
    from ..std_recommend import std_recommend

    if not args.kundb:
        print("❌ 需要指定 --kundb", file=sys.stderr)
        sys.exit(1)
    if not args.datasource:
        print("❌ 需要指定 --datasource", file=sys.stderr)
        sys.exit(1)

    output_dir = Path(args.output_dir) if args.output_dir else Path("./output")
    csv_dir = Path(args.csv_dir) if args.csv_dir else output_dir

    schemas = _resolve_datasource_schemas(
        args.datasource, args.datasources_file or "", csv_dir
    )
    if not schemas:
        print(
            f"❌ 无法解析数据源 '{args.datasource}' 的 filter.schemas："
            "请提供 --datasources-file，或先运行 meta meta 生成 Datasource.csv",
            file=sys.stderr,
        )
        sys.exit(1)

    std_recommend(
        output_dir=output_dir,
        kundb=args.kundb,
        workspace_uuid=args.workspace_uuid,
        datasource_name=args.datasource,
        schemas=schemas,
        csv_dir=csv_dir,
    )


def cmd_schema(args: argparse.Namespace) -> None:
    """meta schema — 输出标准 JSON Schema（供外部 agent 生成标准数据）"""
    from govio.metadata.datasource import SCHEMA_PATH as DATASOURCE_SCHEMA_PATH
    from govio.metadata.metric import SCHEMA_PATH as METRIC_SCHEMA_PATH
    from govio.metadata.relationship import SCHEMA_PATH as RELATIONSHIP_SCHEMA_PATH

    schema_files = {
        "metric": METRIC_SCHEMA_PATH,
        "relationship": RELATIONSHIP_SCHEMA_PATH,
        "datasource": DATASOURCE_SCHEMA_PATH,
    }
    text = schema_files[args.schema_name].read_text(encoding="utf-8")
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
        print(f"✓ Schema 已写入: {args.output}")
    else:
        print(text, end="")


def _resolve_connection_url(
    ds_name: str, url: str, encrypted_password: str | None
) -> tuple[URL, str | None]:
    """回填数据源连接密码（仅进程内存），返回 (URL 对象, 明文密码或 None)。

    委托 crypto.resolve_credential（凭据「解密回填」单点）：脱敏 URL 解密回填为
    SQLAlchemy URL 对象，URL 已带明文密码时直接使用。返回 URL 对象而非明文 URL
    字符串：str/repr 自动打码（***）、percent-encoding 由 SQLAlchemy 处理，明文
    密码只存在于返回的 URL 对象与明文密码值中（进程内存），不得进入 argv /
    stdout / 日志 / 异常堆栈；报错消息一律脱敏（凭据纪律见
    docs/tasks/N1-import-schema-all-sources/FRD.md §4）。

    Args:
        ds_name: 数据源名（仅用于报错）
        url: config.datasources 中的连接 URL（可能已脱敏）
        encrypted_password: Fernet 加密的密码（若有）

    Returns:
        tuple: (SQLAlchemy URL 对象, 明文密码或 None)。URL 对象 str/repr 自动打码

    Raises:
        ValueError: 脱敏 URL 缺 encrypted_password、解密失败或 URL 不合法
            （可读一行式报错，不回显密文/密码）
    """
    return resolve_credential(ds_name, url, encrypted_password)


def cmd_import_schema(args: argparse.Namespace) -> None:
    """meta import-schema — 从已配置数据源一步导入元数据到图库（duckdb / mysql / postgres / trino）"""
    ds_name = args.datasource

    config = ConfigManager().load()
    datasources = config.get("datasources", {})
    if ds_name not in datasources:
        configured = "、".join(sorted(datasources)) or "（无）"
        print(
            f"❌ 数据源 '{ds_name}' 不存在（已配置: {configured}），"
            "请先用 onboard --add-datasource 配置",
            file=sys.stderr,
        )
        sys.exit(1)

    ds_cfg = datasources[ds_name] or {}
    url = (ds_cfg.get("url") or "").strip()
    if not url:
        print(
            f"❌ 数据源 '{ds_name}' 缺少 url 配置项"
            f"（config.datasources.{ds_name}.url），"
            "请重新运行 onboard --add-datasource --overwrite",
            file=sys.stderr,
        )
        sys.exit(1)

    if "://" not in url:
        # 裸路径（无 "://"，如 ./data/local.duckdb）按 DuckDB 文件路径处理
        # （docs/specs/cli.md 数据源表的 duckdb 示例即此形态；PR #32 评审风险 6）
        source, db_path, db_display = "duckdb", url, url
    else:
        # 按归一后 scheme（剥 +driver 后缀）分发 source 类型
        scheme = normalize_scheme(url)
        source = scheme_to_source(scheme)
        if source is None:
            print(
                f"❌ 数据源 '{ds_name}' 的 URL scheme '{scheme or '（无法识别）'}' 不受支持"
                "（支持类型: duckdb / mysql / postgres / trino）；"
                "可回退两步式：meta meta --source <type> --db <url> 后执行 meta graph",
                file=sys.stderr,
            )
            sys.exit(1)

        if source == "duckdb":
            db_path = url.partition("://")[2]
            db_display = db_path
        else:
            # 分发后按 loader 白名单预检（PR #32 评审风险 4）：归一接受任意 +driver
            # 后缀，loader 实际只支持白名单写法（如 mysql 仅 mysql / mysql+pymysql）；
            # 不匹配在此给可读报错（受支持写法清单 + 两步式回退），不落入
            # 「scheme 与 --source 不匹配」的错分支
            full_scheme = url.partition("://")[0].lower()
            supported = SOURCE_URL_SCHEMES.get(source, set())
            if full_scheme not in supported:
                expected = " / ".join(sorted(supported))
                print(
                    f"❌ 数据源 '{ds_name}' 的 URL scheme '{full_scheme}' 不受支持"
                    f"（{SOURCE_LABELS.get(source, source)} 支持写法: {expected}；"
                    "支持类型: duckdb / mysql / postgres / trino）；"
                    f"可回退两步式：meta meta --source {source} --db <url> 后执行 meta graph",
                    file=sys.stderr,
                )
                sys.exit(1)
            try:
                db_path, _ = _resolve_connection_url(
                    ds_name, url, ds_cfg.get("encrypted_password")
                )
            except ValueError as e:
                print(f"❌ {e}", file=sys.stderr)
                sys.exit(1)
            # 报错消息只用脱敏展示名（回填后的完整 URL 只在进程内存进 loader）
            db_display, _ = parse_password_from_url(url)

    schemas = [s.strip() for s in args.schemas.split(",") if s.strip()]
    if not schemas:
        print("❌ 需要指定 --schemas", file=sys.stderr)
        sys.exit(1)

    output = Path(args.output) if args.output else Path("./output")
    assets_dir = Path(args.assets_dir) if args.assets_dir else DEFAULT_ASSETS_DIR

    try:
        result = step_meta_export(
            output,
            source=source,
            db_path=db_path,
            db_display=db_display,
            schemas=schemas,
            datasource_name=ds_name,
        )
    except Exception as e:
        # 连接/读取失败：一行式报错、不抛堆栈；只带异常类型名 + 分类提示，
        # 不携带异常原文（可能内嵌未脱敏 URL），展示目标用脱敏名（PR #32 评审风险 1/5）
        _report_read_failure(f"数据源 '{ds_name}'（{db_display}）", e)
        sys.exit(1)
    if result is None:
        sys.exit(1)

    report_state: dict[str, Any] = {}
    if not _update_graph(
        output,
        args.mode,
        lock_wait=getattr(args, "wait", None),
        lock_fail_fast=getattr(args, "fail_fast", False),
        report_state=report_state,
    ):
        print("❌ import-schema 图数据更新失败（未生成校验报告）", file=sys.stderr)
        sys.exit(1)
    _generate_assets(assets_dir)
    _write_import_report(
        output,
        args.mode,
        getattr(args, "report", None),
        graph_state=report_state.get("graph_state"),
    )
    print("\n✅ import-schema 完成！")


# ---------------------------------------------------------------------------
# CLI entry point
