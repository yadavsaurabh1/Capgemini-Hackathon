import logging
import time
import uuid

import pandas as pd

from app.agent.narrator import fallback_narration, narrate_insights
from app.analytics.pipeline import run_analytics
from app.models.schemas import AnalysisResult
from app.viz.charts import build_charts

logger = logging.getLogger(__name__)


def analyze_csv(df: pd.DataFrame, use_llm: bool = True, analysis_id: str | None = None) -> AnalysisResult:
    start = time.perf_counter()
    analysis_id = analysis_id or f"analysis-{uuid.uuid4().hex[:12]}"

    analytics = run_analytics(df, analysis_id=analysis_id)
    charts = build_charts(
        analytics["dataframe"],
        analytics["trends"],
        analytics["anomalies"],
        analytics["correlations"],
        analytics["categorical_breakdowns"],
    )

    narrated_insights = []
    summary = ""
    if use_llm:
        try:
            narrated_insights, summary = narrate_insights(analytics)
        except Exception as exc:
            logger.exception("LLM narration failed, using fallback: %s", exc)
            narrated_insights, summary = fallback_narration(analytics)
    else:
        narrated_insights, summary = fallback_narration(analytics)

    elapsed = time.perf_counter() - start
    logger.info("Analysis %s completed in %.2fs", analysis_id, elapsed)

    return AnalysisResult(
        analysis_id=analytics["analysis_id"],
        row_count=analytics["row_count"],
        column_count=analytics["column_count"],
        columns=analytics["columns"],
        anomalies=analytics["anomalies"],
        trends=analytics["trends"],
        correlations=analytics["correlations"],
        categorical_breakdowns=analytics["categorical_breakdowns"],
        computed_insights=analytics["computed_insights"],
        narrated_insights=narrated_insights,
        charts=charts,
        summary=summary,
    )
