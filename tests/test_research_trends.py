import numpy as np
import polars as pl
import pytest

from research_trends.analytics import rising_terms, theme_shares
from research_trends.arxiv_client import date_range_query, parse_feed
from research_trends.models import (
    aligned_proba,
    build_tfidf_baseline,
    choose_threshold,
    clean_text,
    evaluate,
)

SAMPLE_FEED = b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"
      xmlns:arxiv="http://arxiv.org/schemas/atom"
      xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/">
  <opensearch:totalResults>1234</opensearch:totalResults>
  <entry>
    <id>http://arxiv.org/abs/2601.01234v2</id>
    <title>Agents that reason</title>
    <summary>We study reasoning agents.</summary>
    <published>2026-01-05T00:00:00Z</published>
    <updated>2026-01-20T00:00:00Z</updated>
    <author><name>Ada Lovelace</name></author>
    <author><name>Alan Turing</name></author>
    <arxiv:primary_category term="cs.AI"/>
    <category term="cs.AI"/>
    <category term="cs.CL"/>
  </entry>
</feed>"""


def test_parse_feed():
    total, papers = parse_feed(SAMPLE_FEED)
    assert total == 1234
    assert len(papers) == 1
    paper = papers[0]
    assert paper.arxiv_id == "2601.01234"
    assert paper.primary_category == "cs.AI"
    assert paper.categories == ["cs.AI", "cs.CL"]
    assert paper.authors == ["Ada Lovelace", "Alan Turing"]
    assert paper.abstract_url == "https://arxiv.org/abs/2601.01234"


def test_date_range_query():
    assert (
        date_range_query("cs.LG", "20250101", "20250630")
        == "cat:cs.LG AND submittedDate:[202501010000 TO 202506302359]"
    )


def test_clean_text_strips_latex():
    assert "MATH" in clean_text("Title", "We minimise $\\mathcal{L}$ over \\theta.")


def _toy_corpus():
    texts, labels = [], []
    vocab = {
        "cs.AI": "agent planning reasoning search heuristic",
        "cs.LG": "gradient optimisation generalisation bounds",
        "cs.CL": "language token translation parsing corpus",
        "cs.CV": "image pixel segmentation detection visual",
        "stat.ML": "estimator variance asymptotic inference bayesian",
    }
    for label, words in vocab.items():
        for i in range(12):
            texts.append(f"{words} variant{i % 3} study{i}")
            labels.append(label)
    return texts, labels


def test_tfidf_baseline_learns_toy_corpus():
    texts, labels = _toy_corpus()
    model = build_tfidf_baseline().fit(texts, labels)
    proba = aligned_proba(model, ["image segmentation of pixels", "agent planning search"])
    assert proba.shape == (2, 5)
    assert proba.sum(axis=1) == pytest.approx([1.0, 1.0])
    from research_trends import CATEGORIES

    assert CATEGORIES[int(proba[0].argmax())] == "cs.CV"
    assert CATEGORIES[int(proba[1].argmax())] == "cs.AI"


def test_evaluate_and_threshold():
    y_true = ["cs.AI", "cs.LG", "cs.CL", "cs.CV"]
    proba = np.array(
        [
            [0.97, 0.01, 0.01, 0.005, 0.005],
            [0.10, 0.80, 0.05, 0.03, 0.02],
            [0.40, 0.30, 0.20, 0.05, 0.05],  # wrong and unsure
            [0.02, 0.03, 0.05, 0.90, 0.00],
        ]
    )
    metrics = evaluate(y_true, proba)
    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["n_test"] == 4
    assert 0.0 <= metrics["expected_calibration_error"] <= 1.0
    chosen = choose_threshold(np.array([0, 1, 2, 3]), proba, target_precision=0.95)
    assert chosen["target_met"]
    assert chosen["auto_tag_precision"] >= 0.95
    assert chosen["coverage"] < 1.0  # the unsure wrong paper is routed away


def test_theme_shares_and_rising_terms():
    papers = pl.DataFrame(
        {
            "title": ["Agent systems", "Diffusion models", "More agents", "Vision"],
            "abstract": [
                "an agent that plans",
                "diffusion for images",
                "agentic reasoning with tools",
                "image classification",
            ],
            "published": [
                "2025-02-01T00:00:00Z",
                "2025-03-01T00:00:00Z",
                "2026-09-01T00:00:00Z",
                "2026-10-01T00:00:00Z",
            ],
        }
    )
    shares = theme_shares(papers)
    agents = shares.filter(pl.col("theme") == "agents").sort("period")
    assert agents["share"].to_list() == [0.5, 0.5]
    rising = rising_terms(
        ["diffusion image model"] * 40,
        ["agent reasoning tools"] * 40,
        min_late=10,
    )
    assert "agent" in rising["term"].to_list()


def test_api_classify_with_injected_model():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from research_trends.api import create_app

    texts, labels = _toy_corpus()
    model = build_tfidf_baseline().fit(texts, labels)
    client = TestClient(create_app(model=model))
    assert client.get("/health").json()["status"] == "ok"
    response = client.post(
        "/classify",
        json={
            "title": "Visual segmentation",
            "abstract": "We segment image pixels for visual detection tasks.",
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["predicted_category"] == "cs.CV"
    assert body["routing"] in {"auto-tag", "human review"}
    assert sum(body["probabilities"].values()) == pytest.approx(1.0, abs=0.01)
