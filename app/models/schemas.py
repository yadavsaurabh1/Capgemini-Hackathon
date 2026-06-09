from typing import Any, Literal

from pydantic import BaseModel, Field


class ColumnProfile(BaseModel):
    name: str
    dtype: str
    non_null_count: int
    null_count: int
    null_pct: float
    unique_count: int
    sample_values: list[str] = Field(default_factory=list)
    numeric_stats: dict[str, float] | None = None


class AnomalyRecord(BaseModel):
    column: str
    row_index: int
    value: Any
    method: str
    score: float
    reason: str


class TrendRecord(BaseModel):
    column: str
    direction: Literal["increasing", "decreasing", "stable", "mixed"]
    slope: float
    r_squared: float
    start_value: float
    end_value: float
    pct_change: float
    summary: str


class CorrelationRecord(BaseModel):
    column_a: str
    column_b: str
    correlation: float
    strength: Literal["weak", "moderate", "strong"]


class CategoricalBreakdown(BaseModel):
    column: str
    unique_count: int
    top_values: list[dict[str, Any]]
    value_column: str | None = None
    value_stats: list[dict[str, Any]] | None = None


class ChartSpec(BaseModel):
    chart_id: str
    title: str
    chart_type: str
    figure_json: dict[str, Any]


class ComputedInsight(BaseModel):
    insight_id: str
    category: Literal["summary", "trend", "anomaly", "correlation", "distribution", "categorical"]
    title: str
    facts: list[str]
    related_columns: list[str] = Field(default_factory=list)
    chart_id: str | None = None
    severity: Literal["info", "warning", "critical"] = "info"


class NarratedInsight(BaseModel):
    insight_id: str
    headline: str
    narrative: str
    recommendation: str | None = None
    confidence: Literal["low", "medium", "high"] = "medium"


class AnalysisResult(BaseModel):
    analysis_id: str
    row_count: int
    column_count: int
    columns: list[ColumnProfile]
    anomalies: list[AnomalyRecord]
    trends: list[TrendRecord]
    correlations: list[CorrelationRecord]
    categorical_breakdowns: list[CategoricalBreakdown] = Field(default_factory=list)
    computed_insights: list[ComputedInsight]
    narrated_insights: list[NarratedInsight]
    charts: list[ChartSpec]
    summary: str
