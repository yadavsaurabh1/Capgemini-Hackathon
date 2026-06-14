from typing import Literal

import numpy as np
import pandas as pd

from app.analytics.columns import analyzable_numeric_columns
from app.models.schemas import CorrelationRecord, TrendRecord

Direction = Literal["increasing", "decreasing", "stable", "mixed"]
Strength = Literal["weak", "moderate", "strong"]


def _classify_direction(slope: float, r_squared: float, pct_change: float) -> Direction:
    if r_squared < 0.3:
        return "mixed"
    if abs(pct_change) < 5:
        return "stable"
    return "increasing" if slope > 0 else "decreasing"


def _ordered_df(df: pd.DataFrame) -> pd.DataFrame:
    for col in df.columns:
        if "date" in str(col).lower():
            parsed = pd.to_datetime(df[col], errors="coerce")
            if parsed.notna().sum() >= len(df) * 0.8:
                return df.assign(_sort_key=parsed).sort_values("_sort_key").drop(columns="_sort_key")
    return df


def detect_trends(df: pd.DataFrame, min_points: int = 5) -> list[TrendRecord]:
    trends: list[TrendRecord] = []
    ordered = _ordered_df(df)
    numeric_cols = [c for c in analyzable_numeric_columns(ordered) if c in ordered.columns]
    if len(numeric_cols) == 0 or len(ordered) < min_points:
        return trends

    x = np.arange(len(ordered), dtype=float)

    for col in numeric_cols:
        series = ordered[col].astype(float)
        if series.isna().sum() > len(series) * 0.5:
            continue

        filled = series.interpolate(limit_direction="both").fillna(series.mean())
        if filled.isna().all():
            continue

        std = filled.std()
        if std > 0:
            inlier_mask = (filled - filled.mean()).abs() <= 3 * std
        else:
            inlier_mask = pd.Series(True, index=filled.index)

        fit_x = x[inlier_mask.values]
        fit_y = filled.values[inlier_mask.values]
        if len(fit_y) < min_points:
            fit_x, fit_y = x, filled.values

        slope, intercept = np.polyfit(fit_x, fit_y, 1)
        predicted = slope * fit_x + intercept
        ss_res = np.sum((fit_y - predicted) ** 2)
        ss_tot = np.sum((fit_y - fit_y.mean()) ** 2)
        r_squared = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0

        start_val = float(filled.iloc[0])
        end_val = float(filled.iloc[-2]) if not bool(inlier_mask.iloc[-1]) else float(filled.iloc[-1])
        pct_change = ((end_val - start_val) / abs(start_val) * 100) if start_val != 0 else 0.0
        direction = _classify_direction(slope, r_squared, pct_change)

        summary = (
            f"{col} shows a {direction} trend "
            f"({pct_change:+.1f}% from first to last row, R²={r_squared:.2f})"
        )

        trends.append(
            TrendRecord(
                column=str(col),
                direction=direction,
                slope=round(float(slope), 6),
                r_squared=round(r_squared, 4),
                start_value=round(start_val, 4),
                end_value=round(end_val, 4),
                pct_change=round(float(pct_change), 2),
                summary=summary,
            )
        )

    return trends


def detect_correlations(df: pd.DataFrame, threshold: float = 0.5) -> list[CorrelationRecord]:
    correlations: list[CorrelationRecord] = []
    numeric_cols = analyzable_numeric_columns(df)
    numeric_df = df[numeric_cols] if numeric_cols else df.select_dtypes(include=[np.number]).iloc[:, :0]
    if numeric_df.shape[1] < 2:
        return correlations

    corr_matrix = numeric_df.corr()
    cols = corr_matrix.columns.tolist()

    for i, col_a in enumerate(cols):
        for col_b in cols[i + 1 :]:
            corr = float(corr_matrix.loc[col_a, col_b])
            if np.isnan(corr) or abs(corr) < threshold:
                continue

            abs_corr = abs(corr)
            strength: Strength = (
                "strong" if abs_corr >= 0.7 else "moderate" if abs_corr >= 0.5 else "weak"
            )

            correlations.append(
                CorrelationRecord(
                    column_a=str(col_a),
                    column_b=str(col_b),
                    correlation=round(corr, 4),
                    strength=strength,
                )
            )

    return sorted(correlations, key=lambda c: abs(c.correlation), reverse=True)
