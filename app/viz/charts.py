import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from app.analytics.columns import analyzable_numeric_columns, safe_chart_id
from app.models.schemas import ChartSpec


def _fig_to_json(fig: go.Figure) -> dict:
    return json.loads(fig.to_json())


def build_charts(
    df: pd.DataFrame,
    trends: list,
    anomalies: list,
    correlations: list,
    categorical_breakdowns: list | None = None,
) -> list[ChartSpec]:
    charts: list[ChartSpec] = []
    numeric_cols = analyzable_numeric_columns(df)

    if numeric_cols:
        melted = df[numeric_cols].melt(var_name="column", value_name="value").dropna()
        if not melted.empty:
            fig = px.box(melted, x="column", y="value", title="Numeric distributions by column")
            fig.update_layout(showlegend=False, height=400)
            charts.append(
                ChartSpec(
                    chart_id="chart-distributions",
                    title="Numeric distributions",
                    chart_type="box",
                    figure_json=_fig_to_json(fig),
                )
            )

        for col in numeric_cols[:4]:
            fig = px.histogram(df, x=col, title=f"Distribution: {col}")
            fig.update_layout(height=350)
            charts.append(
                ChartSpec(
                    chart_id=f"chart-hist-{safe_chart_id(col)}",
                    title=f"Distribution: {col}",
                    chart_type="histogram",
                    figure_json=_fig_to_json(fig),
                )
            )

    for breakdown in (categorical_breakdowns or [])[:6]:
        col = breakdown.column
        counts = df[col].value_counts().head(8).reset_index()
        counts.columns = [col, "count"]
        fig = px.bar(counts, x=col, y="count", title=f"Top values: {col}")
        fig.update_layout(height=350, xaxis_tickangle=-45)
        charts.append(
            ChartSpec(
                chart_id=f"chart-cat-{safe_chart_id(col)}",
                title=f"Breakdown: {col}",
                chart_type="bar",
                figure_json=_fig_to_json(fig),
            )
        )

        if breakdown.value_column and breakdown.value_stats:
            stats_df = pd.DataFrame(breakdown.value_stats)
            fig = px.bar(
                stats_df,
                x="value",
                y="mean",
                title=f"Avg {breakdown.value_column} by {col}",
            )
            fig.update_layout(height=350, xaxis_tickangle=-45)
            charts.append(
                ChartSpec(
                    chart_id=f"chart-cat-avg-{safe_chart_id(col)}",
                    title=f"Avg {breakdown.value_column} by {col}",
                    chart_type="bar",
                    figure_json=_fig_to_json(fig),
                )
            )

    for trend in trends[:5]:
        col = trend.column
        if col not in df.columns:
            continue
        series = df[col].reset_index(drop=True)
        fig = go.Figure()
        fig.add_trace(go.Scatter(y=series, mode="lines+markers", name=col))
        fig.update_layout(title=f"Trend: {col}", xaxis_title="Row index", yaxis_title=col, height=350)
        charts.append(
            ChartSpec(
                chart_id=f"chart-trend-{safe_chart_id(col)}",
                title=f"Trend: {col}",
                chart_type="line",
                figure_json=_fig_to_json(fig),
            )
        )

    anomaly_cols = sorted({a.column for a in anomalies})
    for col in anomaly_cols[:3]:
        if col not in df.columns:
            continue
        fig = px.histogram(df, x=col, title=f"Distribution with outliers: {col}")
        anomaly_vals = [a.value for a in anomalies if a.column == col]
        for val in anomaly_vals[:5]:
            fig.add_vline(x=float(val), line_dash="dash", line_color="red")
        fig.update_layout(height=350)
        charts.append(
            ChartSpec(
                chart_id=f"chart-anomaly-{safe_chart_id(col)}",
                title=f"Outliers: {col}",
                chart_type="histogram",
                figure_json=_fig_to_json(fig),
            )
        )

    for corr in correlations[:3]:
        col_a, col_b = corr.column_a, corr.column_b
        if col_a not in df.columns or col_b not in df.columns:
            continue
        fig = px.scatter(
            df,
            x=col_a,
            y=col_b,
            title=f"{col_a} vs {col_b} (r={corr.correlation:+.2f})",
        )
        fig.update_layout(height=350)
        charts.append(
            ChartSpec(
                chart_id=f"chart-scatter-{safe_chart_id(col_a)}-{safe_chart_id(col_b)}",
                title=f"Correlation: {col_a} & {col_b}",
                chart_type="scatter",
                figure_json=_fig_to_json(fig),
            )
        )

    return charts
