"""Trend analytics over the arXiv snapshot: volume, keywords, collaboration."""

from __future__ import annotations

import re
from collections import Counter

import polars as pl

# Curated research themes tracked for emergence. Matching is substring-based
# on lowercased title+abstract, so "agent" also catches "agentic"/"agents".
THEMES = {
    "agents": ["agent"],
    "reasoning": ["reasoning"],
    "large language models": ["large language model", "llm"],
    "multimodal": ["multimodal", "multi-modal", "vision-language"],
    "diffusion": ["diffusion"],
    "reinforcement learning": ["reinforcement learning"],
    "retrieval / RAG": ["retrieval-augmented", "retrieval augmented", "rag "],
    "alignment & safety": ["alignment", "rlhf", "jailbreak", "red team"],
    "benchmarks & eval": ["benchmark", "evaluation harness"],
    "world models": ["world model"],
    "small / efficient models": ["distillation", "quantization", "pruning", "efficient inference"],
    "synthetic data": ["synthetic data"],
    "interpretability": ["interpretability", "mechanistic", "explainability"],
    "robotics / embodied": ["robot", "embodied"],
}

try:
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS as _SKLEARN_STOP
except Exception:  # pragma: no cover
    _SKLEARN_STOP = frozenset()

STOPWORDS = set(_SKLEARN_STOP) | set(
    """paper propose proposed method approach model models data results show
    learning network networks training task tasks performance state art
    however also more than into such each other across within without
    using used use based via between over under furthermore moreover
    therefore thus hence overall notably importantly significantly""".split()
)


def half_year(published: str) -> str:
    year, month = int(published[:4]), int(published[5:7])
    return f"{year}H{1 if month <= 6 else 2}"


def theme_shares(papers: pl.DataFrame) -> pl.DataFrame:
    """Share of sampled papers mentioning each theme, per half-year."""
    rows = []
    texts = [
        (t + " " + a).lower()
        for t, a in zip(papers["title"].to_list(), papers["abstract"].to_list())
    ]
    periods = [half_year(p) for p in papers["published"].to_list()]
    for period in sorted(set(periods)):
        idx = [i for i, p in enumerate(periods) if p == period]
        for theme, needles in THEMES.items():
            hits = sum(any(n in texts[i] for n in needles) for i in idx)
            rows.append(
                {
                    "period": period,
                    "theme": theme,
                    "papers": len(idx),
                    "mentions": hits,
                    "share": hits / len(idx) if idx else 0.0,
                }
            )
    return pl.DataFrame(rows).sort(["theme", "period"])


def _term_counts(texts: list[str]) -> Counter:
    counts: Counter = Counter()
    for text in texts:
        words = [
            w
            for w in re.findall(r"[a-z][a-z\-]{2,}", text.lower())
            if w not in STOPWORDS
        ]
        terms = set(words) | {
            f"{a} {b}" for a, b in zip(words, words[1:]) if b not in STOPWORDS
        }
        counts.update(terms)
    return counts


def rising_terms(
    early_texts: list[str], late_texts: list[str], top_n: int = 25, min_late: int = 30
) -> pl.DataFrame:
    """Data-driven emergence: document-frequency share growth, early vs late."""
    early, late = _term_counts(early_texts), _term_counts(late_texts)
    rows = []
    for term, late_count in late.items():
        if late_count < min_late:
            continue
        early_share = early.get(term, 0) / max(len(early_texts), 1)
        late_share = late_count / max(len(late_texts), 1)
        rows.append(
            {
                "term": term,
                "early_share": early_share,
                "late_share": late_share,
                "share_change_pp": (late_share - early_share) * 100,
                "growth_ratio": (late_share + 0.001) / (early_share + 0.001),
                "late_papers": late_count,
            }
        )
    return (
        pl.DataFrame(rows)
        .sort("share_change_pp", descending=True)
        .head(top_n)
    )


def collaboration_stats(papers: pl.DataFrame) -> pl.DataFrame:
    return (
        papers.with_columns(
            pl.col("published").str.slice(0, 4).alias("year"),
            pl.col("abstract").str.len_chars().alias("abstract_chars"),
            (pl.col("categories").str.count_matches(";") + 1).alias("n_categories"),
        )
        .group_by(["primary_category", "year"])
        .agg(
            pl.len().alias("papers"),
            pl.col("n_authors").mean().alias("mean_authors"),
            pl.col("n_authors").median().alias("median_authors"),
            (pl.col("n_authors") == 1).mean().alias("solo_author_share"),
            pl.col("abstract_chars").mean().alias("mean_abstract_chars"),
            (pl.col("n_categories") > 1).mean().alias("cross_listed_share"),
            pl.col("n_categories").mean().alias("mean_categories"),
        )
        .sort(["primary_category", "year"])
    )


def cross_listing_pairs(papers: pl.DataFrame, top_n: int = 15) -> pl.DataFrame:
    pairs: Counter = Counter()
    for primary, categories in zip(
        papers["primary_category"].to_list(), papers["categories"].to_list()
    ):
        for other in categories.split(";"):
            if other and other != primary:
                pairs[(primary, other)] += 1
    rows = [
        {"primary_category": p, "also_listed_in": o, "papers": n}
        for (p, o), n in pairs.most_common(top_n)
    ]
    return pl.DataFrame(rows)
