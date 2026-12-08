"""数据标准推荐入口（老路径 CLI）

按 Datasource.filter.schemas 圈定分析范围，用 StandardRecommender 对未贯标列
做 k-NN 推荐，产出**推荐初稿** recommendations_<schema>.csv（Col -> Standard
贯标建议）。初稿不是定稿边：不再直写 COMPLIES_WITH.csv，人审后手工整理定稿
（指引见 `govio.cli.std_recommend` 的提示语），经 `meta graph` 导入。调用方：
`govio-cli meta recommend` 与 `govio.cli.std_recommend.std_recommend`。
导出编排见 `export.py`。
"""

from pathlib import Path

import pandas as pd

from .database import TDSLoader
from .node_id import make_id
from .recommender import create_recommender
from .standard import StandardLoader


def _recommendation_draft(confirm: pd.DataFrame) -> pd.DataFrame:
    """给确认推荐行置首加定稿同构的节点 ID 两列

    :START_ID(Col) / :END_ID(Standard) 与 COMPLIES_WITH.csv 表头逐字同构，由
    `node_id.make_id` 按 `meta meta` 赋 ID 的同口径业务键（column /
    recommended_standard_id）确定性生成，与 Col.csv / Standard.csv 的 :ID(...) 必然
    一致；人工定稿只需保留这两列即得 COMPLIES_WITH.csv。

    Args:
        confirm: recommendation_score > 0 且业务键非空的推荐行（batch_recommend 输出形状）

    Returns:
        pd.DataFrame: 前两列为 :START_ID(Col) / :END_ID(Standard) 的初稿表
    """
    draft = confirm.copy()
    draft.insert(0, ":START_ID(Col)", [make_id("Col", key) for key in draft["column"]])
    draft.insert(
        1,
        ":END_ID(Standard)",
        [make_id("Standard", key) for key in draft["recommended_standard_id"]],
    )
    return draft


def data_standard_recommend(
    output: Path,
    db: str,
    workspace_uuid: str,
    schemas: list[str],
    datasource_name: str,
):
    """数据标准推荐：按 schema 圈定分析范围，产出推荐初稿 recommendations_<schema>.csv

    初稿仅供人工审阅，不直写定稿边 COMPLIES_WITH.csv（breaking，随 0.9.0）；
    定稿流程见 `docs/tasks/A7-recommend-draft-fix/design.md` §3。

    Args:
        output: 推荐结果输出目录
        db: TDS 元数据库 URL
        workspace_uuid: 工作区 UUID
        schemas: 分析范围（来自 Datasource.filter.schemas）
        datasource_name: 数据源名（全限定标识前缀）
    """
    ds_map = dict.fromkeys(schemas, datasource_name)

    std_loader = StandardLoader(db, workspace_uuid, ds_map)
    # 加载数据
    std_compliance = std_loader.StdCompliance  # 已贯标列

    # 创建推荐器
    WEIGHTS = {
        "table": 0.25,  # 表名权重（仅使用从 full_table_name 提取的 table_name）
        "name": 0.35,  # 列名权重
        "comment": 0.25,  # 列注释权重
        "type": 0.05,  # 数据类型权重
        "numeric": 0.10,  # 数值特征权重
    }
    recommender = create_recommender(
        std_compliance=std_compliance,
        weights=WEIGHTS,
        k_neighbors=5,  # 使用5个最近邻
        top_n=3,  # 返回Top 3推荐
    )

    for schema in schemas:
        db_loader = TDSLoader(db, workspace_uuid, [schema], ds_map)
        all_columns = db_loader.Col  # 所有列
        print("Schema=", schema, " columns=", all_columns.shape[0])

        # 批量推荐
        recommendations = recommender.batch_recommend(all_columns)
        confirm = recommendations[recommendations["recommendation_score"] > 0].copy()

        # 业务键缺失的行无法生成节点 ID，不入初稿（不静默、不中断）
        key_ok = confirm["column"].fillna("").astype(str).str.strip().ne("") & confirm[
            "recommended_standard_id"
        ].fillna("").astype(str).str.strip().ne("")
        if not key_ok.all():
            print(
                f"⚠ 跳过 {int((~key_ok).sum())} 条业务键缺失的推荐行"
                "（column / recommended_standard_id 为空）"
            )
            confirm = confirm[key_ok]

        # 落初稿（人审后手工整理为 COMPLIES_WITH.csv 定稿）
        _recommendation_draft(confirm).to_csv(
            output / f"recommendations_{schema}.csv", index=False, encoding="utf-8"
        )
