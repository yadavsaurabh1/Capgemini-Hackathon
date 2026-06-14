import hashlib

import pandas as pd

from app.analytics.anomalies import detect_anomalies
from app.analytics.categorical import analyze_categoricals
from app.analytics.columns import analyzable_numeric_columns, safe_chart_id
from app.analytics.profiler import profile_dataframe
from app.analytics.trends import detect_correlations, detect_trends
from app.models.schemas import ComputedInsight


def _analysis_id_from_df(df: pd.DataFrame) -> str:
    content = pd.util.hash_pandas_object(df, index=True).values.tobytes()
    digest = hashlib.sha256(content).hexdigest()[:12]
    return f"analysis-{digest}"


def build_computed_insights(
    profiles: list,
    anomalies: list,
    trends: list,
    correlations: list,
    categorical_breakdowns: list,
) -> list[ComputedInsight]:
    insights: list[ComputedInsight] = []
    numeric_cols = [p.name for p in profiles if p.numeric_stats]

    insights.append(
        ComputedInsight(
            insight_id="summary-dataset",
            category="summary",
            title="Dataset overview",
            facts=[
                f"{len(profiles)} columns profiled",
                f"{sum(1 for p in profiles if p.null_count > 0)} columns contain missing values",
                f"{len(numeric_cols)} meaningful numeric columns: {', '.join(numeric_cols[:6])}",
                f"{len(categorical_breakdowns)} categorical columns analyzed",
            ],
            related_columns=[p.name for p in profiles],
            chart_id="chart-distributions",
            severity="info",
        )
    )

    for profile in profiles:
        if not profile.numeric_stats:
            continue
        stats = profile.numeric_stats
        insights.append(
            ComputedInsight(
                insight_id=f"distribution-{profile.name}",
                category="distribution",
                title=f"Distribution: {profile.name}",
                facts=[
                    f"Mean {stats['mean']:.2f}, median {stats['median']:.2f}",
                    f"Range {stats['min']:.2f} – {stats['max']:.2f} (std {stats['std']:.2f})",
                ],
                related_columns=[profile.name],
                chart_id=f"chart-hist-{safe_chart_id(profile.name)}",
                severity="info",
            )
        )

    for breakdown in categorical_breakdowns[:6]:
        top = breakdown.top_values[:3]
        top_text = ", ".join(f"{v['value']} ({v['pct']}%)" for v in top)
        facts = [f"{breakdown.unique_count} unique values; top: {top_text}"]
        if breakdown.value_stats:
            best = breakdown.value_stats[0]
            facts.append(
                f"Highest avg {breakdown.value_column}: {best['value']} (${best['mean']:.2f})"
            )
        chart_id = (
            f"chart-cat-avg-{safe_chart_id(breakdown.column)}"
            if breakdown.value_stats
            else f"chart-cat-{safe_chart_id(breakdown.column)}"
        )
        insights.append(
            ComputedInsight(
                insight_id=f"categorical-{breakdown.column}",
                category="categorical",
                title=f"Breakdown by {breakdown.column}",
                facts=facts,
                related_columns=[breakdown.column],
                chart_id=chart_id,
                severity="info",
            )
        )

    for trend in trends[:5]:
        if trend.direction in ("increasing", "decreasing"):
            insights.append(
                ComputedInsight(
                    insight_id=f"trend-{trend.column}",
                    category="trend",
                    title=f"Trend in {trend.column}",
                    facts=[trend.summary],
                    related_columns=[trend.column],
                    chart_id=f"chart-trend-{safe_chart_id(trend.column)}",
                    severity="info",
                )
            )

    if anomalies:
        by_col: dict[str, int] = {}
        for a in anomalies:
            by_col[a.column] = by_col.get(a.column, 0) + 1
        top_col = max(by_col, key=by_col.get)
        insights.append(
            ComputedInsight(
                insight_id="anomalies-summary",
                category="anomaly",
                title="Statistical outliers detected",
                facts=[
                    f"{len(anomalies)} outlier(s) found across {len(by_col)} column(s)",
                    f"Most affected column: {top_col} ({by_col[top_col]} outlier(s))",
                ],
                related_columns=list(by_col.keys()),
                chart_id=f"chart-anomaly-{safe_chart_id(top_col)}",
                severity="warning" if len(anomalies) >= 3 else "info",
            )
        )

    for corr in correlations[:3]:
        insights.append(
            ComputedInsight(
                insight_id=f"corr-{corr.column_a}-{corr.column_b}",
                category="correlation",
                title=f"Correlation: {corr.column_a} & {corr.column_b}",
                facts=[
                    f"Pearson correlation: {corr.correlation:+.2f} ({corr.strength})",
                ],
                related_columns=[corr.column_a, corr.column_b],
                chart_id=f"chart-scatter-{safe_chart_id(corr.column_a)}-{safe_chart_id(corr.column_b)}",
                severity="info",
            )
        )

    return insights


def run_analytics(df: pd.DataFrame, analysis_id: str | None = None) -> dict:
    profiles = profile_dataframe(df)
    analyzable_cols = set(analyzable_numeric_columns(df))
    profiles_for_insights = [
        p for p in profiles if p.numeric_stats is None or p.name in analyzable_cols
    ]

    anomalies = detect_anomalies(df)
    trends = detect_trends(df)
    correlations = detect_correlations(df)
    categorical_breakdowns = analyze_categoricals(df)
    computed_insights = build_computed_insights(
        profiles_for_insights, anomalies, trends, correlations, categorical_breakdowns
    )

    return {
        "analysis_id": analysis_id or _analysis_id_from_df(df),
        "row_count": len(df),
        "column_count": len(df.columns),
        "columns": profiles,
        "anomalies": anomalies,
        "trends": trends,
        "correlations": correlations,
        "categorical_breakdowns": categorical_breakdowns,
        "computed_insights": computed_insights,
        "dataframe": df,
    }
