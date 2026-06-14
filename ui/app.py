import io
import json

import pandas as pd
import plotly.io as pio
import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"


def _plain_text(text: str) -> str:
    """Escape text so Streamlit does not treat $ or ` as markdown/LaTeX."""
    if not text:
        return ""
    return text.replace("\\", "\\\\").replace("$", "\\$").replace("`", "'")


st.set_page_config(page_title="CSV Insight Agent", page_icon="📊", layout="wide")

st.title("📊 CSV Insight Agent")
st.caption("Upload a CSV to discover trends, anomalies, and narrated business insights.")

with st.sidebar:
    st.header("Settings")
    api_url = st.text_input("API URL", value=API_URL)
    use_llm = st.checkbox("Use LLM narration", value=True)
    st.markdown("---")
    st.markdown("**How it works**")
    st.markdown(
        "1. Statistical analysis runs deterministically\n"
        "2. Charts are generated from real data\n"
        "3. Cursor (or OpenAI) narrates insights from verified facts"
    )

uploaded = st.file_uploader("Upload CSV", type=["csv"])

if uploaded is not None:
    preview_df = pd.read_csv(uploaded)
    st.subheader("Data preview")
    st.dataframe(preview_df.head(20), width="stretch")
    st.write(f"**{len(preview_df)}** rows · **{len(preview_df.columns)}** columns")

    if st.button("Analyze", type="primary"):
        with st.spinner("Analyzing your data..."):
            uploaded.seek(0)
            files = {"file": (uploaded.name, uploaded.getvalue(), "text/csv")}
            params = {"use_llm": str(use_llm).lower()}
            try:
                resp = requests.post(f"{api_url}/analyze", files=files, params=params, timeout=120)
                resp.raise_for_status()
                result = resp.json()
            except requests.exceptions.ConnectionError:
                st.error("Cannot reach the API. Start it with: `uvicorn app.api.main:app --reload`")
                st.stop()
            except requests.exceptions.HTTPError:
                st.error(f"API error: {resp.text}")
                st.stop()

        st.success(f"Analysis complete — ID: `{result['analysis_id']}`")

        st.subheader("Executive summary")
        st.markdown(_plain_text(result["summary"]))

        chart_map = {c["chart_id"]: c for c in result["charts"]}

        st.subheader("Insights")
        for insight in result["narrated_insights"]:
            with st.expander(insight["headline"], expanded=True):
                st.markdown(_plain_text(insight["narrative"]))
                if insight.get("recommendation"):
                    st.markdown(f"**Recommendation:** {_plain_text(insight['recommendation'])}")
                st.caption(f"Confidence: {insight['confidence']} · ID: {insight['insight_id']}")

                matched = next(
                    (ci for ci in result["computed_insights"] if ci["insight_id"] == insight["insight_id"]),
                    None,
                )
                if matched and matched.get("chart_id") and matched["chart_id"] in chart_map:
                    chart_id = matched["chart_id"]
                    fig = pio.from_json(json.dumps(chart_map[chart_id]["figure_json"]))
                    st.plotly_chart(fig, width="stretch", key=f"insight-{insight['insight_id']}-{chart_id}")

        st.subheader("All charts")
        cols = st.columns(2)
        for i, chart in enumerate(result["charts"]):
            with cols[i % 2]:
                fig = pio.from_json(json.dumps(chart["figure_json"]))
                st.plotly_chart(fig, width="stretch", key=f"all-{chart['chart_id']}")

        with st.expander("Raw analysis details"):
            st.json(
                {
                    "anomalies": result["anomalies"][:20],
                    "trends": result["trends"],
                    "correlations": result["correlations"],
                    "columns": result["columns"],
                }
            )

else:
    st.markdown(
        "### Get started\n"
        "Upload a CSV file to analyze. Try the sample at `eval/golden/sales_sample.csv`."
    )
