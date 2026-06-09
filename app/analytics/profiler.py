import pandas as pd

from app.models.schemas import ColumnProfile


def profile_dataframe(df: pd.DataFrame) -> list[ColumnProfile]:
    profiles: list[ColumnProfile] = []
    row_count = len(df)

    for col in df.columns:
        series = df[col]
        null_count = int(series.isna().sum())
        non_null = series.dropna()
        unique_count = int(non_null.nunique())

        sample_values = [str(v) for v in non_null.head(3).tolist()]

        numeric_stats = None
        if pd.api.types.is_numeric_dtype(series):
            if len(non_null) > 0:
                numeric_stats = {
                    "min": float(non_null.min()),
                    "max": float(non_null.max()),
                    "mean": float(non_null.mean()),
                    "median": float(non_null.median()),
                    "std": float(non_null.std()) if len(non_null) > 1 else 0.0,
                }

        profiles.append(
            ColumnProfile(
                name=str(col),
                dtype=str(series.dtype),
                non_null_count=row_count - null_count,
                null_count=null_count,
                null_pct=round((null_count / row_count) * 100, 2) if row_count else 0.0,
                unique_count=unique_count,
                sample_values=sample_values,
                numeric_stats=numeric_stats,
            )
        )

    return profiles
