"""Streamlit dashboard: trends, emerging themes, paste-an-abstract classifier.

Run:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import streamlit as st

from research_trends import CATEGORIES, CATEGORY_NAMES
from research_trends.models import aligned_proba, build_tfidf_baseline, clean_text

ROOT = Path(__file__).resolve().parents[1]

st.set_page_config(page_title="Research Trend Intelligence", layout="wide")
st.title("Research Trend Intelligence Platform")
st.caption(
    "What is AI research actually working on in 2025-2026? "
    "arXiv metadata snapshot (CC0) across cs.AI, cs.LG, cs.CL, cs.CV, stat.ML."
)


@st.cache_data
def load_csv(relative: str) -> pl.DataFrame:
    return pl.read_csv(ROOT / relative)


@st.cache_resource
def train_classifier():
    sample = load_csv("data/sample_papers.csv")
    texts = [
        clean_text(t, a)
        for t, a in zip(sample["title"].to_list(), sample["abstract"].to_list())
    ]
    return build_tfidf_baseline().fit(texts, sample["primary_category"].to_list())


tab_trends, tab_themes, tab_classify = st.tabs(
    ["Submission trends", "Emerging themes", "Classify a paper"]
)

with tab_trends:
    counts = load_csv("data/processed/monthly_counts.csv").filter(
        ~pl.col("partial_month")
    )
    pivot = counts.pivot(on="category", index="month", values="submissions").sort("month")
    st.line_chart(pivot.to_pandas().set_index("month"))
    st.subheader("Year-over-year growth (Jan-Nov)")
    st.dataframe(load_csv("data/processed/monthly_growth_yoy.csv").to_pandas())
    st.subheader("Collaboration and abstract patterns")
    st.dataframe(load_csv("data/processed/collaboration_stats.csv").to_pandas())

with tab_themes:
    shares = load_csv("data/processed/theme_shares.csv")
    pivot = shares.pivot(on="period", index="theme", values="share")
    periods = [c for c in pivot.columns if c != "theme"]
    change = pivot.with_columns(
        ((pl.col(periods[-1]) - pl.col(periods[0])) * 100).alias("change_pp")
    ).sort("change_pp", descending=True)
    st.bar_chart(change.to_pandas().set_index("theme")["change_pp"])
    st.dataframe(change.to_pandas())
    st.subheader("Fastest-rising terms (data-driven, early vs late period)")
    st.dataframe(load_csv("data/processed/rising_terms.csv").to_pandas())

with tab_classify:
    metrics_path = ROOT / "reports" / "metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text())
        best = metrics["models"][metrics["best_model"]]["test"]
        st.info(
            f"Best model ({metrics['best_model']}): macro-F1 {best['macro_f1']:.3f} "
            f"on papers submitted from {metrics['split_dates']['test_start']} "
            f"(n={best['n_test']:,}). The demo below trains the TF-IDF baseline "
            "on the committed sample."
        )
    title = st.text_input("Paper title")
    abstract = st.text_area("Abstract", height=180)
    if st.button("Classify") and title and abstract:
        proba = aligned_proba(train_classifier(), [clean_text(title, abstract)])[0]
        ranked = sorted(zip(CATEGORIES, proba), key=lambda pair: -pair[1])
        for label, probability in ranked:
            st.write(f"**{label}** — {CATEGORY_NAMES[label]}")
            st.progress(float(probability), text=f"{probability:.1%}")
        confidence = float(ranked[0][1])
        if confidence >= 0.80:
            st.success(f"Auto-tag as {ranked[0][0]} (confidence {confidence:.1%})")
        else:
            st.warning(
                f"Route to human review (top confidence {confidence:.1%} < 80%)"
            )
