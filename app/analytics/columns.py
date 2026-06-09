import re

import numpy as np
import pandas as pd

_ID_NAME_PATTERN = re.compile(r"\b(id|uuid|guid|key|index|sku|code)\b", re.IGNORECASE)


def safe_chart_id(name: str) -> str:
    return name.replace(" ", "-").replace("(", "").replace(")", "").replace("/", "-")


def is_identifier_column(name: str, series: pd.Series) -> bool:
    if _ID_NAME_PATTERN.search(name):
        return True

    if not pd.api.types.is_numeric_dtype(series):
        return False

    non_null = series.dropna()
    if len(non_null) < 5:
        return False

    unique_ratio = non_null.nunique() / len(non_null)
    if unique_ratio < 0.95:
        return False

    diffs = non_null.sort_values().diff().dropna()
    if len(diffs) > 0 and (diffs == 1).mean() > 0.85:
        return True

    return unique_ratio >= 0.99


def analyzable_numeric_columns(df: pd.DataFrame) -> list[str]:
    cols = []
    for col in df.select_dtypes(include=[np.number]).columns:
        if not is_identifier_column(str(col), df[col]):
            cols.append(str(col))
    return cols


def categorical_columns(df: pd.DataFrame, max_unique: int = 50) -> list[str]:
    cols = []
    for col in df.columns:
        series = df[col]
        if pd.api.types.is_numeric_dtype(series):
            continue
        if is_identifier_column(str(col), series):
            continue
        unique_count = series.nunique(dropna=True)
        if 1 < unique_count <= max_unique:
            cols.append(str(col))
    return cols
