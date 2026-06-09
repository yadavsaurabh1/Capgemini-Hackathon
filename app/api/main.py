import io
import logging
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.models.schemas import AnalysisResult
from app.services.analyzer import analyze_csv

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    logging.getLogger().setLevel(settings.log_level)
    if settings.llm_provider == "cursor":
        logger.info("Data analysis agent API started (provider=cursor, model=%s)", settings.cursor_model)
    else:
        logger.info("Data analysis agent API started (provider=openai, model=%s)", settings.openai_model)
    yield


app = FastAPI(
    title="CSV Insight Agent",
    description="Analyzes CSVs, detects trends/anomalies, and narrates insights.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze", response_model=AnalysisResult)
async def analyze(
    file: UploadFile = File(...),
    use_llm: bool = True,
):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a CSV file.")

    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV: {exc}") from exc

    if df.empty:
        raise HTTPException(status_code=400, detail="CSV file is empty.")

    if len(df) > 100_000:
        raise HTTPException(status_code=400, detail="CSV exceeds 100,000 row limit.")

    try:
        return analyze_csv(df, use_llm=use_llm)
    except Exception as exc:
        logger.exception("Analysis failed")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {exc}") from exc
