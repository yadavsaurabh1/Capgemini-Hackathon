import json
import logging
import os
import re

from langchain_openai import ChatOpenAI
from pydantic import ValidationError

from app.agent.prompts import NARRATION_SYSTEM_PROMPT, NARRATION_USER_TEMPLATE
from app.config import get_settings
from app.models.schemas import ComputedInsight, NarratedInsight

logger = logging.getLogger(__name__)


def _format_profiles(columns) -> str:
    lines = []
    for c in columns:
        stats = ""
        if c.numeric_stats:
            stats = f" | stats: {c.numeric_stats}"
        lines.append(f"- {c.name} ({c.dtype}): {c.null_pct}% null, {c.unique_count} unique{stats}")
    return "\n".join(lines) or "None"


def _format_trends(trends) -> str:
    if not trends:
        return "No significant trends detected."
    return "\n".join(f"- {t.summary}" for t in trends)


def _format_anomalies(anomalies) -> str:
    if not anomalies:
        return "No outliers detected."
    return "\n".join(
        f"- Row {a.row_index}, {a.column}={a.value}: {a.reason}" for a in anomalies[:15]
    )


def _format_correlations(correlations) -> str:
    if not correlations:
        return "No strong correlations found."
    return "\n".join(
        f"- {c.column_a} & {c.column_b}: r={c.correlation:+.2f} ({c.strength})" for c in correlations
    )


def _format_categoricals(breakdowns) -> str:
    if not breakdowns:
        return "No categorical breakdowns computed."
    lines = []
    for b in breakdowns:
        top = ", ".join(f"{v['value']} ({v['pct']}%)" for v in b.top_values[:5])
        line = f"- {b.column} ({b.unique_count} unique): top values — {top}"
        if b.value_stats:
            avg = ", ".join(f"{s['value']}=${s['mean']:.2f}" for s in b.value_stats[:3])
            line += f"; highest avg {b.value_column}: {avg}"
        lines.append(line)
    return "\n".join(lines)


def _format_insights(insights: list[ComputedInsight]) -> str:
    return "\n".join(
        f"- [{i.insight_id}] {i.title}: {'; '.join(i.facts)}" for i in insights
    )


def _extract_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return json.loads(text)


def _build_user_prompt(analytics: dict) -> str:
    return NARRATION_USER_TEMPLATE.format(
        row_count=analytics["row_count"],
        column_count=analytics["column_count"],
        column_names=", ".join(c.name for c in analytics["columns"]),
        profiles_text=_format_profiles(analytics["columns"]),
        trends_text=_format_trends(analytics["trends"]),
        anomalies_text=_format_anomalies(analytics["anomalies"]),
        correlations_text=_format_correlations(analytics["correlations"]),
        categorical_text=_format_categoricals(analytics.get("categorical_breakdowns", [])),
        insights_text=_format_insights(analytics["computed_insights"]),
    )


def _invoke_openai(system_prompt: str, user_prompt: str) -> str:
    settings = get_settings()
    llm = ChatOpenAI(
        model=settings.openai_model,
        api_key=settings.openai_api_key,
        temperature=0.2,
    )
    response = llm.invoke(
        [
            ("system", system_prompt),
            ("human", user_prompt),
        ]
    )
    return response.content if isinstance(response.content, str) else str(response.content)


def _invoke_cursor(system_prompt: str, user_prompt: str) -> str:
    from cursor_sdk import Agent, AgentOptions, LocalAgentOptions

    settings = get_settings()
    prompt = f"{system_prompt}\n\n{user_prompt}"

    result = Agent.prompt(
        prompt,
        AgentOptions(
            api_key=settings.cursor_api_key,
            model=settings.cursor_model,
            local=LocalAgentOptions(cwd=os.getcwd()),
        ),
    )

    if result.status != "finished":
        raise RuntimeError(f"Cursor agent finished with status: {result.status}")

    text = result.result
    if not text:
        raise RuntimeError("Cursor agent returned empty narration")

    return text


def _invoke_llm(system_prompt: str, user_prompt: str) -> str:
    settings = get_settings()
    if settings.llm_provider == "cursor":
        return _invoke_cursor(system_prompt, user_prompt)
    return _invoke_openai(system_prompt, user_prompt)


def narrate_insights(analytics: dict) -> tuple[list[NarratedInsight], str]:
    user_prompt = _build_user_prompt(analytics)
    content = _invoke_llm(NARRATION_SYSTEM_PROMPT, user_prompt)
    parsed = _extract_json(content)

    narrated: list[NarratedInsight] = []
    for item in parsed.get("insights", []):
        try:
            narrated.append(NarratedInsight(**item))
        except ValidationError as exc:
            logger.warning("Skipping invalid narrated insight: %s", exc)

    executive_summary = parsed.get("executive_summary", "Analysis complete.")
    return narrated, executive_summary


def fallback_narration(analytics: dict) -> tuple[list[NarratedInsight], str]:
    narrated = []
    for insight in analytics["computed_insights"]:
        narrated.append(
            NarratedInsight(
                insight_id=insight.insight_id,
                headline=insight.title,
                narrative=" ".join(insight.facts),
                recommendation=None,
                confidence="medium",
            )
        )

    summary = (
        f"Analyzed {analytics['row_count']} rows across {analytics['column_count']} columns. "
        f"Found {len(analytics['anomalies'])} outlier(s), "
        f"{len(analytics['trends'])} trend(s), and "
        f"{len(analytics['correlations'])} correlation(s)."
    )
    return narrated, summary
