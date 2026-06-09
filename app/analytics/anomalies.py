import numpy as np
import pandas as pd

from app.analytics.columns import analyzable_numeric_columns
from app.models.schemas import AnomalyRecord


def detect_anomalies(df: pd.DataFrame, z_threshold: float = 3.0, max_per_column: int = 10) -> list[AnomalyRecord]:
    anomalies: list[AnomalyRecord] = []

    for col in analyzable_numeric_columns(df):
        series = df[col].dropna()
        if len(series) < 5:
            continue

        mean = series.mean()
        std = series.std()
        if std == 0 or np.isnan(std):
            continue

        z_scores = (df[col] - mean) / std
        mask = z_scores.abs() >= z_threshold
        indices = df.index[mask].tolist()[:max_per_column]

        for idx in indices:
            value = df.at[idx, col]
            if pd.isna(value):
                continue
            score = float(abs(z_scores.at[idx]))
            anomalies.append(
                AnomalyRecord(
                    column=str(col),
                    row_index=int(idx),
                    value=float(value) if isinstance(value, (int, float, np.floating, np.integer)) else value,
                    method="z_score",
                    score=round(score, 3),
                    reason=f"Value deviates {score:.1f} standard deviations from the mean ({mean:.2f})",
                )
            )

    return anomalies
