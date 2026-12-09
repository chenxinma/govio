"""meta recommend 初稿行为测试 — 落 recommendations_<schema>.csv，不直写定稿边"""

import pandas as pd
import pytest

from govio.cli.std_recommend import std_recommend
from govio.metadata import recommend_entry
from govio.metadata.node_id import make_id
from govio.metadata.recommend_entry import data_standard_recommend

DRAFT_COLUMNS = [
    ":START_ID(Col)",
    ":END_ID(Standard)",
    "column",
    "column_name",
    "full_table_name",
    "name",
    "table_name",
    "dtype",
    "data_type",
    "recommended_standard_id",
    "recommended_standard_name",
    "recommendation_score",
    "top_recommendations",
]


class _StubStdLoader:
    def __init__(self, *args, **kwargs) -> None:
        self.StdCompliance = pd.DataFrame()


class _StubTdsLoader:
    def __init__(self, *args, **kwargs) -> None:
        self.Col = pd.DataFrame({"column": []})


class _StubRecommender:
    def __init__(self, recommendations: pd.DataFrame) -> None:
        self._recommendations = recommendations

    def batch_recommend(self, columns: pd.DataFrame) -> pd.DataFrame:
        return self._recommendations.copy()


def _recommendation_rows() -> pd.DataFrame:
    """batch_recommend 输出形状的桩数据：
    a=正分+键全 → 入初稿；b=0 分 → 过滤；c=standard_id 空 → 剔除；
    d=column 空 → 剔除；e=正分+键全 → 入初稿。
    """
    return pd.DataFrame(
        {
            "column": ["ds.s1.t1.a", "ds.s1.t1.b", "ds.s1.t1.c", "", "ds.s1.t1.e"],
            "column_name": ["a", "b", "c", "d", "e"],
            "full_table_name": ["ds.s1.t1"] * 5,
            "name": ["甲", "乙", "丙", "丁", "戊"],
            "table_name": ["t1"] * 5,
            "dtype": ["int"] * 5,
            "data_type": ["int"] * 5,
            "recommended_standard_id": ["STD-1", "STD-2", "", "STD-3", "STD-4"],
            "recommended_standard_name": ["标准一", "标准二", "", "标准三", "标准四"],
            "recommendation_score": [0.9, 0.0, 0.6, 0.5, 0.4],
            "top_recommendations": [
                '[{"standard_id": "STD-1", "standard_name": "标准一", "score": 0.9, "rank": 1}]'
            ]
            * 5,
        }
    )


@pytest.fixture
def stub_pipeline(monkeypatch):
    def _install(recommendations: pd.DataFrame) -> None:
        monkeypatch.setattr(recommend_entry, "StandardLoader", _StubStdLoader)
        monkeypatch.setattr(recommend_entry, "TDSLoader", _StubTdsLoader)
        monkeypatch.setattr(
            recommend_entry,
            "create_recommender",
            lambda **kwargs: _StubRecommender(recommendations),
        )

    return _install


def test_writes_draft_per_schema_without_complies_with(tmp_path, stub_pipeline):
    stub_pipeline(_recommendation_rows())
    data_standard_recommend(
        output=tmp_path,
        db="sqlite://",
        workspace_uuid="u",
        schemas=["s1", "s2"],
        datasource_name="ds",
    )
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "recommendations_s1.csv",
        "recommendations_s2.csv",
    ]
    assert not (tmp_path / "COMPLIES_WITH.csv").exists()


def test_draft_keeps_positive_score_rows_with_resolvable_keys(
    tmp_path, stub_pipeline, capsys
):
    stub_pipeline(_recommendation_rows())
    data_standard_recommend(
        output=tmp_path,
        db="sqlite://",
        workspace_uuid="u",
        schemas=["s1"],
        datasource_name="ds",
    )
    draft = pd.read_csv(tmp_path / "recommendations_s1.csv")
    assert draft["column"].tolist() == ["ds.s1.t1.a", "ds.s1.t1.e"]
    assert "⚠ 跳过 2 条业务键缺失的推荐行" in capsys.readouterr().out


def test_draft_columns_begin_with_complies_with_pair(tmp_path, stub_pipeline):
    stub_pipeline(_recommendation_rows())
    data_standard_recommend(
        output=tmp_path,
        db="sqlite://",
        workspace_uuid="u",
        schemas=["s1"],
        datasource_name="ds",
    )
    draft = pd.read_csv(tmp_path / "recommendations_s1.csv")
    assert list(draft.columns) == DRAFT_COLUMNS
    assert draft[":START_ID(Col)"].tolist() == [
        make_id("Col", "ds.s1.t1.a"),
        make_id("Col", "ds.s1.t1.e"),
    ]
    assert draft[":END_ID(Standard)"].tolist() == [
        make_id("Standard", "STD-1"),
        make_id("Standard", "STD-4"),
    ]


def test_draft_header_written_when_no_positive_scores(tmp_path, stub_pipeline):
    rows = _recommendation_rows()
    rows["recommendation_score"] = 0.0
    stub_pipeline(rows)
    data_standard_recommend(
        output=tmp_path,
        db="sqlite://",
        workspace_uuid="u",
        schemas=["s1"],
        datasource_name="ds",
    )
    draft = pd.read_csv(tmp_path / "recommendations_s1.csv")
    assert draft.empty
    assert list(draft.columns) == DRAFT_COLUMNS


def test_std_recommend_hints_draft_location_and_finalize_flow(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(
        "govio.cli.std_recommend.data_standard_recommend", lambda **kwargs: None
    )
    std_recommend(
        output_dir=tmp_path,
        kundb="mysql+pymysql://x",
        workspace_uuid="u",
        datasource_name="ds",
        schemas=["s1", "s2"],
        csv_dir=tmp_path,
    )
    out = capsys.readouterr().out
    assert str(tmp_path / "recommendations_s1.csv") in out
    assert str(tmp_path / "recommendations_s2.csv") in out
    assert "COMPLIES_WITH.csv" in out
    assert "meta graph" in out
    assert "关系文件已生成" not in out


def test_std_recommend_does_not_report_stale_complies_with(
    tmp_path, monkeypatch, capsys
):
    (tmp_path / "COMPLIES_WITH.csv").write_text(
        ":START_ID(Col),:END_ID(Standard)\n", encoding="utf-8"
    )
    monkeypatch.setattr(
        "govio.cli.std_recommend.data_standard_recommend", lambda **kwargs: None
    )
    std_recommend(
        output_dir=tmp_path,
        kundb="mysql+pymysql://x",
        workspace_uuid="u",
        datasource_name="ds",
        schemas=["s1"],
        csv_dir=tmp_path,
    )
    out = capsys.readouterr().out
    assert "关系文件已生成" not in out
    assert "recommendations_s1.csv" in out
