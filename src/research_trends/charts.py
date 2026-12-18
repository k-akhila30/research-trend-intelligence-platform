"""Polished SVG charts (text format, diff-friendly in git)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

COLORS = {
    "cs.AI": "#b23a48",
    "cs.LG": "#26547c",
    "cs.CL": "#2a9d8f",
    "cs.CV": "#e9c46a",
    "stat.ML": "#6d597a",
}
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.dpi": 150,
    }
)


def monthly_volume(counts: pl.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for category, color in COLORS.items():
        sub = counts.filter(
            (pl.col("category") == category) & (~pl.col("partial_month"))
        ).sort("month")
        ax.plot(
            sub["month"].to_list(),
            sub["submissions"].to_list(),
            label=category,
            color=color,
            linewidth=2.2,
            marker="o",
            markersize=3,
        )
    ax.set_title("arXiv submissions per month by category (2025-2026)", fontsize=12, weight="bold")
    ax.set_ylabel("Papers submitted (incl. cross-listed)")
    ax.tick_params(axis="x", rotation=55, labelsize=8)
    for label in ax.get_xticklabels():
        label.set_ha("left")
    ax.legend(frameon=False, ncol=5, loc="upper left")
    fig.tight_layout()
    fig.savefig(out, format="svg")
    plt.close(fig)


def theme_emergence(shares: pl.DataFrame, out: Path, top_n: int = 8) -> None:
    pivot = shares.pivot(on="period", index="theme", values="share")
    periods = [c for c in pivot.columns if c != "theme"]
    first, last = periods[0], periods[-1]
    ranked = pivot.with_columns(
        ((pl.col(last) - pl.col(first)) * 100).alias("change_pp")
    ).sort("change_pp", descending=True)
    top = ranked.head(top_n)
    bottom = ranked.tail(3)
    shown = pl.concat([top, bottom]).sort("change_pp")
    fig, ax = plt.subplots(figsize=(9, 5.2))
    colors = ["#b23a48" if v < 0 else "#2a9d8f" for v in shown["change_pp"].to_list()]
    ax.barh(shown["theme"].to_list(), shown["change_pp"].to_list(), color=colors)
    for i, (change, start, end) in enumerate(
        zip(shown["change_pp"].to_list(), shown[first].to_list(), shown[last].to_list())
    ):
        ax.text(
            change + (0.4 if change >= 0 else -0.4),
            i,
            f"{start:.0%} -> {end:.0%}",
            va="center",
            ha="left" if change >= 0 else "right",
            fontsize=9,
        )
    ax.set_xlabel(f"Change in share of sampled papers mentioning theme, {first} to {last} (pp)")
    ax.set_title("Which research themes are emerging?", fontsize=12, weight="bold")
    ax.axvline(0, color="#333333", linewidth=0.8)
    fig.tight_layout()
    fig.savefig(out, format="svg")
    plt.close(fig)


def confusion_heatmap(matrix: list[list[int]], labels: list[str], title: str, out: Path) -> None:
    arr = np.array(matrix, dtype=float)
    row_pct = arr / arr.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    image = ax.imshow(row_pct, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted primary category")
    ax.set_ylabel("True primary category")
    ax.set_title(title, fontsize=12, weight="bold")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(
                j,
                i,
                f"{row_pct[i, j]:.0%}\n({int(arr[i, j])})",
                ha="center",
                va="center",
                fontsize=9,
                color="white" if row_pct[i, j] > 0.55 else "#1a1a1a",
            )
    fig.colorbar(image, ax=ax, shrink=0.85, label="Share of true class")
    fig.tight_layout()
    fig.savefig(out, format="svg")
    plt.close(fig)


def coverage_curve(curves: dict[str, list[dict]], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    for name, rows in curves.items():
        ax.plot(
            [r["coverage"] * 100 for r in rows],
            [r["auto_tag_precision"] * 100 for r in rows],
            marker="o",
            linewidth=2.2,
            label=name,
        )
        for r in rows:
            ax.annotate(
                f"{r['threshold']:.2f}",
                (r["coverage"] * 100, r["auto_tag_precision"] * 100),
                textcoords="offset points",
                xytext=(4, 4),
                fontsize=8,
            )
    ax.axhline(95, color="#b23a48", linestyle="--", linewidth=1.2, label="95% precision target")
    ax.set_xlabel("Auto-tagged coverage of incoming papers (%)")
    ax.set_ylabel("Precision on auto-tagged papers (%)")
    ax.set_title("Auto-tagging trade-off (labels = confidence threshold)", fontsize=12, weight="bold")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, format="svg")
    plt.close(fig)
