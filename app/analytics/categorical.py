import pandas as pd

from app.analytics.columns import categorical_columns
from app.models.schemas import CategoricalBreakdown


def analyze_categoricals(
    df: pd.DataFrame,
    value_column: str | None = None,
    max_columns: int = 5,
    top_n: int = 5,
) -> list[CategoricalBreakdown]:
    breakdowns: list[CategoricalBreakdown] = []

    if value_column is None:
        for col in df.columns:
            lower = str(col).lower()
            if "amount" in lower or "price" in lower or "revenue" in lower or "sales" in lower:
                if pd.api.types.is_numeric_dtype(df[col]):
                    value_column = str(col)
                    break

    for col in categorical_columns(df)[:max_columns]:
        counts = df[col].value_counts(dropna=True).head(top_n)
        top_values = [
            {"value": str(idx), "count": int(count), "pct": round(count / len(df) * 100, 1)}
            for idx, count in counts.items()
        ]

        value_stats = None
        if value_column and value_column in df.columns:
            grouped = df.groupby(col, dropna=True)[value_column].mean().sort_values(ascending=False).head(top_n)
            value_stats = [
                {"value": str(idx), "mean": round(float(val), 2)} for idx, val in grouped.items()
            ]

        breakdowns.append(
            CategoricalBreakdown(
                column=col,
                unique_count=int(df[col].nunique(dropna=True)),
                top_values=top_values,
                value_column=value_column,
                value_stats=value_stats,
            )
        )

    return breakdowns
