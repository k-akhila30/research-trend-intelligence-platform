# Data dictionary

Source: arXiv API (`export.arxiv.org/api/query`), descriptive metadata under
CC0. Snapshot fetched 2026-12-18; exact queries are recorded in
`data/raw/snapshot_manifest.json` when the fetch script runs (raw data is
gitignored; processed aggregates and a demo sample are committed). Paper PDFs
are never redistributed — records link to `https://arxiv.org/abs/<id>`.

## Monthly counts (`data/processed/monthly_counts.csv`)

One row per category per month, Jan 2025 – Dec 2026, from
`cat:<category> AND submittedDate:[...]` with `opensearch:totalResults`.
Counts include cross-listed papers (a paper listed in cs.AI and cs.CL counts
in both), so category totals overlap and must not be summed into a grand
total. Dec 2026 is month-to-date (through 2026-12-18) and flagged
`partial_month=true`; it is excluded from charts and growth calculations.

| Column | Meaning |
|---|---|
| `category` | arXiv category queried (cs.AI, cs.LG, cs.CL, cs.CV, stat.ML) |
| `month` | Submission month, `YYYY-MM` |
| `submissions` | Papers submitted that month listing this category |
| `partial_month` | True only for Dec 2026 (snapshot cut-off) |

## Paper sample (`data/raw/papers_sample.csv`, demo subset committed)

Stratified sample for modelling and theme analytics: for each category and
each anchor month (Feb/May/Aug/Nov of 2025 and 2026), papers were fetched in
submission order starting 20% into the month and filtered to those whose
**primary** category is the queried category, keeping 75 per anchor month
(600 per category, 3,000 total before de-duplication). Anchor months keep
API result sets small — half-year windows at large offsets timed out — while
covering every half-year twice for the temporal train/test split. This is a
sample of convenience within each anchor month, not a uniform random sample
of all submissions; theme shares are therefore estimates for the sampled
papers, while monthly volume counts are exact API totals.

| Column | Meaning |
|---|---|
| `arxiv_id` | arXiv identifier (version suffix stripped) |
| `title`, `abstract` | Descriptive metadata (CC0) |
| `published`, `updated` | First-submission and last-update timestamps (UTC) |
| `primary_category` | Author-chosen primary category — the classification label |
| `categories` | All listed categories, `;`-separated |
| `n_authors`, `authors` | Author count and names (`;`-separated; raw only) |

## Processed tables (`data/processed/`)

- `monthly_growth_yoy.csv` — Jan–Nov submission totals 2025 vs 2026 per
  category with year-over-year growth % (DuckDB SQL).
- `theme_shares.csv` — share of sampled papers mentioning each curated theme
  per half-year (substring match on title+abstract).
- `rising_terms.csv` — data-driven term emergence: document-frequency share
  in 2025 anchor months vs Aug/Nov 2026, ranked by percentage-point change.
- `collaboration_stats.csv` — mean/median authors, solo-author share, mean
  abstract length, cross-listing share, by category and year (sample).
- `cross_listing_pairs.csv` — most common (primary, also-listed-in) pairs.
