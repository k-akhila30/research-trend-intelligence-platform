"""FastAPI service: classify a paper abstract, serve trend tables.

Run:  uvicorn research_trends.api:app --reload
The classifier trains lazily on the committed demo sample
(data/sample_papers.csv) so the service runs with no downloads; set
RESEARCH_TRENDS_MODEL=embeddings to use the MiniLM model instead.
"""

from __future__ import annotations

import os
from pathlib import Path

import polars as pl
from fastapi import FastAPI
from pydantic import BaseModel, Field

from research_trends import CATEGORIES, CATEGORY_NAMES
from research_trends.models import (
    EmbeddingClassifier,
    aligned_proba,
    build_tfidf_baseline,
    clean_text,
)

ROOT = Path(__file__).resolve().parents[2]
AUTO_TAG_THRESHOLD = 0.80  # see reports/metrics.json for the measured trade-off


class ClassifyRequest(BaseModel):
    title: str = Field(min_length=3)
    abstract: str = Field(min_length=20)


class ClassifyResponse(BaseModel):
    predicted_category: str
    category_name: str
    confidence: float
    probabilities: dict[str, float]
    auto_tag: bool
    routing: str


def train_demo_model():
    sample = pl.read_csv(ROOT / "data" / "sample_papers.csv")
    texts = [
        clean_text(t, a)
        for t, a in zip(sample["title"].to_list(), sample["abstract"].to_list())
    ]
    labels = sample["primary_category"].to_list()
    if os.environ.get("RESEARCH_TRENDS_MODEL") == "embeddings":
        return EmbeddingClassifier().fit(texts, labels)
    return build_tfidf_baseline().fit(texts, labels)


def create_app(model=None) -> FastAPI:
    app = FastAPI(title="Research Trend Intelligence", version="0.1.0")
    state: dict = {"model": model}

    def get_model():
        if state["model"] is None:
            state["model"] = train_demo_model()
        return state["model"]

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "categories": CATEGORIES}

    @app.post("/classify", response_model=ClassifyResponse)
    def classify(request: ClassifyRequest) -> ClassifyResponse:
        proba = aligned_proba(
            get_model(), [clean_text(request.title, request.abstract)]
        )[0]
        best = int(proba.argmax())
        confidence = float(proba[best])
        auto_tag = confidence >= AUTO_TAG_THRESHOLD
        return ClassifyResponse(
            predicted_category=CATEGORIES[best],
            category_name=CATEGORY_NAMES[CATEGORIES[best]],
            confidence=round(confidence, 4),
            probabilities={
                label: round(float(p), 4) for label, p in zip(CATEGORIES, proba)
            },
            auto_tag=auto_tag,
            routing="auto-tag" if auto_tag else "human review",
        )

    @app.get("/trends/monthly")
    def monthly_trends() -> list[dict]:
        frame = pl.read_csv(ROOT / "data" / "processed" / "monthly_counts.csv")
        return frame.to_dicts()

    @app.get("/trends/themes")
    def theme_trends() -> list[dict]:
        frame = pl.read_csv(ROOT / "data" / "processed" / "theme_shares.csv")
        return frame.to_dicts()

    return app


app = create_app()
