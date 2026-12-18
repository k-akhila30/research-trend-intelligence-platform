"""Fetch a dated arXiv snapshot: monthly submission counts + a paper sample.

Two products, both from the public arXiv API (metadata CC0, 1 req / 3 s):

1. Monthly counts per category, Jan 2025 - Dec 2026 (Dec 2026 is month-to-date
   at snapshot time), using opensearch:totalResults with max_results=1.
2. A stratified paper sample for modelling: for each category and half-year
   window, two slices of the submission-ordered result set (starting at 25%
   and 75% of the window total, sized from the monthly counts) are fetched and
   filtered to papers whose *primary* category is the queried category.

Outputs land in data/raw/ (gitignored) plus a snapshot manifest recording the
exact queries and fetch date for reproducibility.
"""

from __future__ import annotations

import calendar
import csv
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from research_trends.arxiv_client import ArxivClient, date_range_query  # noqa: E402

CATEGORIES = ["cs.AI", "cs.LG", "cs.CL", "cs.CV", "stat.ML"]
# Anchor months spread across the two years. Half-year windows made the
# arXiv API scan tens of thousands of results per slice (very slow at large
# offsets); anchor months keep result sets small while still covering every
# half-year twice, which is what the temporal train/test split needs.
ANCHOR_MONTHS = [
    (2025, 2), (2025, 5), (2025, 8), (2025, 11),
    (2026, 2), (2026, 5), (2026, 8), (2026, 11),
]
SLICE_FRACTION = 0.20  # start 20% into the month's submission order
SLICE_FETCH = 250  # fetched per page before primary-category filtering
SLICE_KEEP = 75  # kept per anchor month after filtering (paginate until reached)
SLICE_MAX_PAGES = 5  # most cat:X papers are cross-listed; primary share can be ~15%
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"


def month_bounds(year: int, month: int, cap: date) -> tuple[str, str]:
    last = calendar.monthrange(year, month)[1]
    end = min(date(year, month, last), cap)
    return f"{year:04d}{month:02d}01", end.strftime("%Y%m%d")


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    snapshot_date = date.today()
    cap = date(2026, 12, 18)
    client = ArxivClient(timeout=45.0)
    queries: list[str] = []
    sample_only = "--sample-only" in sys.argv

    # 1) Monthly counts -------------------------------------------------
    counts: list[dict] = []
    if sample_only and (RAW / "monthly_counts.csv").exists():
        with open(RAW / "monthly_counts.csv", newline="") as fh:
            for row in csv.DictReader(fh):
                row["submissions"] = int(row["submissions"])
                counts.append(row)
        print(f"loaded {len(counts)} monthly counts from checkpoint", flush=True)
    for category in CATEGORIES if not counts else []:
        for year in (2025, 2026):
            for month in range(1, 13):
                start, end = month_bounds(year, month, cap)
                if start > end:
                    continue
                q = date_range_query(category, start, end)
                queries.append(q)
                total, _ = client.query(q, max_results=1)
                counts.append(
                    {
                        "category": category,
                        "month": f"{year:04d}-{month:02d}",
                        "submissions": total,
                        "partial_month": end != f"{year:04d}{month:02d}{calendar.monthrange(year, month)[1]:02d}",
                    }
                )
                print(f"count {category} {year}-{month:02d}: {total}", flush=True)

    with open(RAW / "monthly_counts.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(counts[0]))
        writer.writeheader()
        writer.writerows(counts)

    # Window totals from monthly counts, for slice offsets.
    def month_total(category: str, year: int, month: int) -> int:
        for row in counts:
            if row["category"] == category and row["month"] == f"{year:04d}-{month:02d}":
                return row["submissions"]
        return 0

    # 2) Stratified paper sample ---------------------------------------
    checkpoint_path = RAW / "sample_checkpoint.json"
    papers: dict[str, dict] = {}
    done_slices: list[str] = []
    if checkpoint_path.exists():
        checkpoint = json.loads(checkpoint_path.read_text())
        papers = checkpoint["papers"]
        done_slices = checkpoint["done_slices"]
        print(f"resuming: {len(papers)} papers, {len(done_slices)} slices done", flush=True)
    for category in CATEGORIES:
        for year, month in ANCHOR_MONTHS:
            start, end = month_bounds(year, month, cap)
            total = month_total(category, year, month)
            q = date_range_query(category, start, end)
            for fraction in [SLICE_FRACTION]:
                slice_key = f"{category}|{start}|{end}|{fraction}"
                if slice_key in done_slices:
                    continue
                offset = int(total * fraction)
                kept = 0
                fetched = 0
                for page in range(SLICE_MAX_PAGES):
                    if kept >= SLICE_KEEP:
                        break
                    page_offset = offset + page * SLICE_FETCH
                    queries.append(f"{q} start={page_offset} max={SLICE_FETCH}")
                    _, batch = client.query(
                        q, start=page_offset, max_results=SLICE_FETCH
                    )
                    fetched += len(batch)
                    for paper in batch:
                        if paper.primary_category != category:
                            continue
                        if paper.arxiv_id in papers:
                            continue
                        papers[paper.arxiv_id] = {
                            "arxiv_id": paper.arxiv_id,
                            "title": paper.title,
                            "abstract": paper.abstract,
                            "published": paper.published,
                            "updated": paper.updated,
                            "primary_category": paper.primary_category,
                            "categories": ";".join(paper.categories),
                            "n_authors": len(paper.authors),
                            "authors": ";".join(paper.authors),
                        }
                        kept += 1
                        if kept >= SLICE_KEEP:
                            break
                batch = [None] * fetched  # for the log line below
                done_slices.append(slice_key)
                checkpoint_path.write_text(
                    json.dumps({"papers": papers, "done_slices": done_slices})
                )
                print(
                    f"sample {category} {start}-{end} @{fraction}: "
                    f"fetched {len(batch)}, kept {kept}, total {len(papers)}",
                    flush=True,
                )

    rows = sorted(papers.values(), key=lambda r: r["published"])
    with open(RAW / "papers_sample.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    manifest = {
        "snapshot_date": snapshot_date.isoformat(),
        "source": "arXiv API (export.arxiv.org), descriptive metadata CC0",
        "categories": CATEGORIES,
        "anchor_months": ANCHOR_MONTHS,
        "slice_fraction": SLICE_FRACTION,
        "slice_fetch": SLICE_FETCH,
        "slice_keep": SLICE_KEEP,
        "api_requests": client.request_count,
        "papers_sampled": len(rows),
        "queries": queries,
    }
    (RAW / "snapshot_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"DONE papers={len(rows)} requests={client.request_count}", flush=True)


if __name__ == "__main__":
    main()
