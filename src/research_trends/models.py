"""Category classifiers: TF-IDF baseline vs MiniLM embedding model.

Task: predict a paper's primary arXiv category from title + abstract.
The interesting question is not just accuracy but *drift*: models are
trained on earlier papers and tested on the most recent months, and a
confidence threshold routes low-confidence papers to human review
(auto-tagging with a coverage/precision trade-off).
"""

from __future__ import annotations

import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline

from research_trends import CATEGORIES

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def clean_text(title: str, abstract: str) -> str:
    text = f"{title}. {abstract}"
    text = re.sub(r"\$[^$]*\$", " MATH ", text)  # inline LaTeX -> token
    text = re.sub(r"\\[a-zA-Z]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def build_tfidf_baseline() -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=40_000,
                    sublinear_tf=True,
                    lowercase=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=6.0, max_iter=1000, class_weight="balanced"
                ),
            ),
        ]
    )


class EmbeddingClassifier:
    """MiniLM sentence embeddings (ONNX via fastembed) + logistic regression.

    fastembed is an optional dependency (`pip install .[embeddings]`); it
    downloads the ~90 MB MiniLM ONNX model on first use. No API key needed.
    """

    def __init__(self, model_name: str = EMBEDDING_MODEL):
        self.model_name = model_name
        self._embedder = None
        self.clf = LogisticRegression(
            C=4.0, max_iter=1000, class_weight="balanced"
        )
        self.classes_: np.ndarray | None = None

    def _embed(self, texts: list[str]) -> np.ndarray:
        if self._embedder is None:
            try:
                from fastembed import TextEmbedding
            except ImportError as exc:
                raise RuntimeError(
                    "fastembed is not installed; run: pip install '.[embeddings]'"
                ) from exc
            self._embedder = TextEmbedding(self.model_name)
        return np.array(list(self._embedder.embed(texts, batch_size=64)))

    def fit(self, texts: list[str], y: list[str]) -> "EmbeddingClassifier":
        self.clf.fit(self._embed(texts), y)
        self.classes_ = self.clf.classes_
        return self

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        return self.clf.predict_proba(self._embed(texts))

    def predict(self, texts: list[str]) -> np.ndarray:
        proba = self.predict_proba(texts)
        return self.classes_[proba.argmax(axis=1)]


def aligned_proba(model, texts: list[str], labels: list[str] = CATEGORIES) -> np.ndarray:
    """predict_proba reordered to the canonical label order."""
    proba = model.predict_proba(texts)
    if hasattr(model, "named_steps"):  # sklearn Pipeline
        classes = list(model.named_steps["clf"].classes_)
    else:
        classes = list(model.classes_)
    out = np.zeros((len(texts), len(labels)))
    for j, label in enumerate(labels):
        if label in classes:
            out[:, j] = proba[:, classes.index(label)]
    return out


def expected_calibration_error(y_true_idx: np.ndarray, proba: np.ndarray, bins: int = 10) -> float:
    confidence = proba.max(axis=1)
    correct = (proba.argmax(axis=1) == y_true_idx).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (confidence > lo) & (confidence <= hi)
        if mask.sum():
            ece += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(ece)


def coverage_at_thresholds(
    y_true_idx: np.ndarray, proba: np.ndarray, thresholds: list[float]
) -> list[dict]:
    """Auto-tag coverage and precision if only confident papers are auto-tagged."""
    confidence = proba.max(axis=1)
    correct = proba.argmax(axis=1) == y_true_idx
    rows = []
    for threshold in thresholds:
        mask = confidence >= threshold
        rows.append(
            {
                "threshold": threshold,
                "coverage": float(mask.mean()),
                "auto_tag_precision": float(correct[mask].mean()) if mask.sum() else None,
                "n_auto_tagged": int(mask.sum()),
            }
        )
    return rows


def choose_threshold(
    y_true_idx: np.ndarray, proba: np.ndarray, target_precision: float = 0.95
) -> dict:
    """Lowest threshold reaching target auto-tag precision on validation data."""
    candidates = [round(0.30 + 0.02 * i, 2) for i in range(36)]  # 0.30..1.00
    for row in coverage_at_thresholds(y_true_idx, proba, candidates):
        if row["auto_tag_precision"] is not None and row["auto_tag_precision"] >= target_precision:
            return {**row, "target_precision": target_precision, "target_met": True}
    best = coverage_at_thresholds(y_true_idx, proba, candidates)[-1]
    return {**best, "target_precision": target_precision, "target_met": False}


def evaluate(y_true: list[str], proba: np.ndarray, labels: list[str] = CATEGORIES) -> dict:
    label_index = {label: i for i, label in enumerate(labels)}
    y_idx = np.array([label_index[y] for y in y_true])
    y_pred_idx = proba.argmax(axis=1)
    per_class_f1 = f1_score(y_idx, y_pred_idx, average=None, labels=range(len(labels)))
    matrix = confusion_matrix(y_idx, y_pred_idx, labels=range(len(labels)))
    return {
        "accuracy": float(accuracy_score(y_idx, y_pred_idx)),
        "macro_f1": float(f1_score(y_idx, y_pred_idx, average="macro")),
        "per_class_f1": {label: float(per_class_f1[i]) for i, label in enumerate(labels)},
        "confusion_matrix": matrix.tolist(),
        "labels": labels,
        "expected_calibration_error": expected_calibration_error(y_idx, proba),
        "coverage_curve": coverage_at_thresholds(
            y_idx, proba, [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
        ),
        "n_test": int(len(y_true)),
    }
