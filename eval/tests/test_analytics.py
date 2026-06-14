import json
from pathlib import Path

import pandas as pd
import pytest

from app.analytics.anomalies import detect_anomalies
from app.analytics.pipeline import run_analytics
from app.analytics.trends import detect_correlations, detect_trends
from app.services.analyzer import analyze_csv
from app.viz.charts import build_charts

GOLDEN_DIR = Path(__file__).resolve().parents[1] / "golden"


@pytest.fixture
def sales_df() -> pd.DataFrame:
    return pd.read_csv(GOLDEN_DIR / "sales_sample.csv")


@pytest.fixture
def expected() -> dict:
    with open(GOLDEN_DIR / "expected_sales.json") as f:
        return json.load(f)


def test_dataset_shape(sales_df: pd.DataFrame, expected: dict):
    assert len(sales_df) >= expected["min_rows"]
    assert len(sales_df.columns) >= expected["min_columns"]
    for col in expected["required_numeric_columns"]:
        assert col in sales_df.columns


def test_anomaly_detection(sales_df: pd.DataFrame, expected: dict):
    anomalies = detect_anomalies(sales_df)
    assert len(anomalies) >= expected["min_anomalies"]
    anomaly_cols = {a.column for a in anomalies}
    assert anomaly_cols.intersection(expected["anomaly_columns"])


def test_trend_detection(sales_df: pd.DataFrame, expected: dict):
    trends = detect_trends(sales_df)
    assert len(trends) >= expected["min_trends"]
    increasing = {t.column for t in trends if t.direction == "increasing"}
    assert increasing.intersection(expected["increasing_trend_columns"])


def test_correlation_detection(sales_df: pd.DataFrame, expected: dict):
    correlations = detect_correlations(sales_df)
    assert len(correlations) >= expected["min_correlations"]
    pairs = {(c.column_a, c.column_b) for c in correlations}
    pairs |= {(b, a) for a, b in pairs}
    for pair in expected["strong_correlation_pairs"]:
        tup = tuple(pair)
        assert tup in pairs or (tup[1], tup[0]) in pairs


def test_full_pipeline_reproducibility(sales_df: pd.DataFrame, expected: dict):
    run1 = run_analytics(sales_df, analysis_id="test-run")
    run2 = run_analytics(sales_df, analysis_id="test-run")

    assert run1["analysis_id"] == run2["analysis_id"]
    assert len(run1["anomalies"]) == len(run2["anomalies"])
    assert len(run1["trends"]) == len(run2["trends"])
    assert len(run1["correlations"]) == len(run2["correlations"])


def test_charts_generated(sales_df: pd.DataFrame, expected: dict):
    analytics = run_analytics(sales_df)
    charts = build_charts(
        analytics["dataframe"],
        analytics["trends"],
        analytics["anomalies"],
        analytics["correlations"],
    )
    assert len(charts) >= expected["min_charts"]


def test_analyze_without_llm(sales_df: pd.DataFrame, expected: dict):
    result = analyze_csv(sales_df, use_llm=False)
    assert result.row_count >= expected["min_rows"]
    assert len(result.computed_insights) >= expected["min_computed_insights"]
    assert result.summary
    assert result.narrated_insights


def test_analysis_id_is_content_derived(sales_df: pd.DataFrame):
    first = analyze_csv(sales_df, use_llm=False)
    second = analyze_csv(sales_df, use_llm=False)
    assert first.analysis_id == second.analysis_id
    assert first.analysis_id.startswith("analysis-")
