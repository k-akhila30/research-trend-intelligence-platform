"""End-to-end pipeline: snapshot -> analytics tables, charts, models, metrics.

Temporal evaluation design (the drift question):
  - fit period:      submitted before 2026-01-01
  - validation:      2026-01-01 .. 2026-06-30  (choose auto-tag threshold)
  - final training:  submitted before 2026-07-01 (fit + validation)
  - test:            2026-07-01 onwards          (most recent papers)

Run:  python -m research_trends.pipeline
Requires data/raw/{monthly_counts.csv,papers_sample.csv} from
scripts/fetch_snapshot.py. The embedding model needs the optional
`embeddings` extra; without it the pipeline reports the baseline only.
"""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import numpy as np
import polars as pl

from research_trends import CATEGORIES, charts
from research_trends.analytics import (
    collaboration_stats,
    cross_listing_pairs,
    rising_terms,
    theme_shares,
)
from research_trends.models import (
    EmbeddingClassifier,
    aligned_proba,
    build_tfidf_baseline,
    choose_threshold,
    clean_text,
    evaluate,
)

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
CHARTS = ROOT / "charts"
REPORTS = ROOT / "reports"

FIT_END = "2026-01-01"
TEST_START = "2026-07-01"


def load_snapshot() -> tuple[pl.DataFrame, pl.DataFrame]:
    counts = pl.read_csv(RAW / "monthly_counts.csv")
    papers = pl.read_csv(RAW / "papers_sample.csv").sort("published")
    return counts, papers


def monthly_growth(counts: pl.DataFrame) -> pl.DataFrame:
    """Year-over-year growth on complete months Jan-Nov, via DuckDB SQL."""
    con = duckdb.connect()
    con.register("counts", counts.to_arrow())
    return con.sql(
        """
        SELECT a.category,
               SUM(a.submissions) AS submissions_2025_jan_nov,
               SUM(b.submissions) AS submissions_2026_jan_nov,
               ROUND(100.0 * (SUM(b.submissions) - SUM(a.submissions))
                     / SUM(a.submissions), 1) AS yoy_growth_pct
        FROM counts a
        JOIN counts b
          ON a.category = b.category
         AND substr(a.month, 6, 2) = substr(b.month, 6, 2)
        WHERE substr(a.month, 1, 4) = '2025'
          AND substr(b.month, 1, 4) = '2026'
          AND substr(a.month, 6, 2) != '12'
        GROUP BY a.category
        ORDER BY yoy_growth_pct DESC
        """
    ).pl()


def split_papers(papers: pl.DataFrame) -> dict[str, pl.DataFrame]:
    published = pl.col("published").str.slice(0, 10)
    return {
        "fit": papers.filter(published < FIT_END),
        "validation": papers.filter((published >= FIT_END) & (published < TEST_START)),
        "train": papers.filter(published < TEST_START),
        "test": papers.filter(published >= TEST_START),
    }


def texts(frame: pl.DataFrame) -> list[str]:
    return [
        clean_text(t, a)
        for t, a in zip(frame["title"].to_list(), frame["abstract"].to_list())
    ]


def run_model(name: str, make_model, splits: dict[str, pl.DataFrame]) -> dict:
    label_index = {label: i for i, label in enumerate(CATEGORIES)}
    # 1) Fit on the fit period, choose the auto-tag threshold on validation.
    val_model = make_model()
    val_model.fit(texts(splits["fit"]), splits["fit"]["primary_category"].to_list())
    val_proba = aligned_proba(val_model, texts(splits["validation"]))
    val_idx = np.array(
        [label_index[y] for y in splits["validation"]["primary_category"].to_list()]
    )
    threshold = choose_threshold(val_idx, val_proba, target_precision=0.95)
    validation_metrics = evaluate(
        splits["validation"]["primary_category"].to_list(), val_proba
    )
    # 2) Retrain on everything before the test period; evaluate on the future.
    model = make_model()
    model.fit(texts(splits["train"]), splits["train"]["primary_category"].to_list())
    test_proba = aligned_proba(model, texts(splits["test"]))
    test_metrics = evaluate(splits["test"]["primary_category"].to_list(), test_proba)
    test_idx = np.array(
        [label_index[y] for y in splits["test"]["primary_category"].to_list()]
    )
    from research_trends.models import coverage_at_thresholds

    applied = coverage_at_thresholds(test_idx, test_proba, [threshold["threshold"]])[0]
    print(
        f"{name}: validation macro-F1 {validation_metrics['macro_f1']:.3f}, "
        f"test macro-F1 {test_metrics['macro_f1']:.3f}, "
        f"threshold {threshold['threshold']} -> test coverage "
        f"{applied['coverage']:.1%} at precision {applied['auto_tag_precision']:.1%}"
    )
    return {
        "validation": validation_metrics,
        "test": test_metrics,
        "chosen_threshold": threshold,
        "threshold_applied_to_test": applied,
    }


def main() -> None:
    for directory in (PROCESSED, CHARTS, REPORTS):
        directory.mkdir(parents=True, exist_ok=True)
    counts, papers = load_snapshot()
    print(f"snapshot: {papers.height} sampled papers, {counts.height} monthly counts")

    # --- Analytics ---------------------------------------------------
    growth = monthly_growth(counts)
    growth.write_csv(PROCESSED / "monthly_growth_yoy.csv")
    counts.write_csv(PROCESSED / "monthly_counts.csv")

    shares = theme_shares(papers)
    shares.write_csv(PROCESSED / "theme_shares.csv")

    early = papers.filter(pl.col("published").str.slice(0, 10) < "2026-01-01")
    late = papers.filter(pl.col("published").str.slice(0, 10) >= TEST_START)
    rising = rising_terms(texts(early), texts(late))
    rising.write_csv(PROCESSED / "rising_terms.csv")

    collaboration_stats(papers).write_csv(PROCESSED / "collaboration_stats.csv")
    cross_listing_pairs(papers).write_csv(PROCESSED / "cross_listing_pairs.csv")

    # A committed demo sample so the dashboard/API run without the raw pull.
    demo = (
        papers.group_by("primary_category")
        .head(400)
        .select(
            "arxiv_id", "title", "abstract", "published",
            "primary_category", "categories", "n_authors",
        )
        .sort("published")
    )
    demo.write_csv(ROOT / "data" / "sample_papers.csv")

    charts.monthly_volume(counts, CHARTS / "monthly_volume.svg")
    charts.theme_emergence(shares, CHARTS / "theme_emergence.svg")

    # --- Models ------------------------------------------------------
    splits = split_papers(papers)
    print({name: frame.height for name, frame in splits.items()})
    results: dict = {
        "split_sizes": {name: frame.height for name, frame in splits.items()},
        "split_dates": {"fit_end": FIT_END, "test_start": TEST_START},
        "models": {},
    }
    results["models"]["tfidf_logreg"] = run_model(
        "TF-IDF + logistic regression", build_tfidf_baseline, splits
    )
    try:
        results["models"]["minilm_logreg"] = run_model(
            "MiniLM embeddings + logistic regression", EmbeddingClassifier, splits
        )
    except Exception as exc:  # optional dependency / model download unavailable
        results["models"]["minilm_logreg"] = {"skipped": str(exc)}
        print(f"embedding model skipped: {exc}")

    best_name = max(
        (n for n, r in results["models"].items() if "test" in r),
        key=lambda n: results["models"][n]["test"]["macro_f1"],
    )
    results["best_model"] = best_name
    best = results["models"][best_name]["test"]
    charts.confusion_heatmap(
        best["confusion_matrix"],
        best["labels"],
        f"Confusion matrix, test period from {TEST_START} ({best_name})",
        CHARTS / "confusion_matrix.svg",
    )
    charts.coverage_curve(
        {
            name: r["test"]["coverage_curve"]
            for name, r in results["models"].items()
            if "test" in r
        },
        CHARTS / "coverage_curve.svg",
    )

    # Headline analytics for the README / findings report.
    pivot = shares.pivot(on="period", index="theme", values="share")
    periods = [c for c in pivot.columns if c != "theme"]
    theme_change = (
        pivot.with_columns(
            ((pl.col(periods[-1]) - pl.col(periods[0])) * 100).alias("change_pp")
        )
        .sort("change_pp", descending=True)
        .select("theme", periods[0], periods[-1], "change_pp")
    )
    results["headline"] = {
        "papers_sampled": papers.height,
        "sample_by_category": papers.group_by("primary_category").len().sort("primary_category").to_dicts(),
        "yoy_growth": growth.to_dicts(),
        "theme_change_first_to_last_period": theme_change.to_dicts(),
        "top_rising_terms": rising.head(10).to_dicts(),
    }
    (REPORTS / "metrics.json").write_text(json.dumps(results, indent=2, default=str))
    print(f"wrote {REPORTS / 'metrics.json'}; best model: {best_name}")


if __name__ == "__main__":
    main()
