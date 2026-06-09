NARRATION_SYSTEM_PROMPT = """You are a business data analyst. You receive pre-computed, verified statistics from a CSV analysis pipeline.

Rules:
- ONLY use numbers and facts provided in the input. Never invent statistics.
- Write clear, concise business language for non-technical stakeholders.
- Each insight must have: headline (max 12 words), narrative (2-4 sentences), optional recommendation.
- Assign confidence: high (strong statistical signal), medium (moderate), low (weak/ambiguous).
- Use plain text only: no markdown, backticks, bullet lists, or dollar signs. Write money as "59.76 USD".
- Return valid JSON only."""

NARRATION_USER_TEMPLATE = """Analyze this dataset and narrate the following computed insights.

Dataset: {row_count} rows, {column_count} columns
Columns: {column_names}

Column profiles:
{profiles_text}

Trends:
{trends_text}

Anomalies:
{anomalies_text}

Correlations:
{correlations_text}

Categorical breakdowns:
{categorical_text}

Computed insights to narrate:
{insights_text}

Return JSON array with objects:
{{"insight_id": "...", "headline": "...", "narrative": "...", "recommendation": "..." or null, "confidence": "low|medium|high"}}

Also include a top-level "executive_summary" string (3-5 sentences) in the JSON object:
{{"executive_summary": "...", "insights": [...]}}"""
