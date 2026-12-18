# Research Trend Intelligence Platform

**What is AI research actually working on in 2025–2026 — and can a model
auto-tag incoming papers into the right research area as the field drifts?**

An end-to-end analytics + ML project on a dated snapshot of arXiv descriptive
metadata (CC0, fetched 2026-12-18) across five categories — cs.AI, cs.LG,
cs.CL, cs.CV, stat.ML. It combines exact monthly submission counts from the
arXiv API with a balanced 3,000-paper sample for theme analytics and a
temporal-drift classification experiment: TF-IDF baseline vs MiniLM sentence
embeddings, trained on earlier papers and tested on the most recent ones,
with a confidence threshold that routes uncertain papers to human review.

![Monthly arXiv submissions by category](charts/monthly_volume.svg)

## Headline findings

- **cs.AI is exploding — and it is partly a labelling effect.** Submissions
  listing cs.AI grew **+43.1% year-over-year** (Jan–Nov 2025 vs 2026:
  41,794 → 59,798), overtaking cs.LG (+29.8%), ahead of cs.CL (+23.5%),
  stat.ML (+21.6%) and cs.CV (+20.5%). But cs.AI is also a cross-listing
  magnet: in the sample, 266 cs.CL-primary and 212 cs.LG-primary papers also
  list cs.AI, and only ~15% of papers listing cs.AI have it as their primary
  category. Headline "AI growth" overstates growth in AI-primary work.
- **Evaluation is the emerging theme.** Papers mentioning benchmarks/eval
  rose from 22.1% of the sample (2025H1) to 29.5% (2026H2), **+7.3pp** —
  the largest theme gain. Agents rose 10.1% → 14.1% (+4.0pp) and world
  models roughly tripled from a small base (0.4% → 1.5%). Meanwhile
  reinforcement learning mentions fell 8.7% → 4.5% (−4.1pp) and explicit
  "large language model" mentions eased 28.4% → 25.6% — saturation, not
  disappearance: LLM work increasingly presents as agents/eval work.
- **The fastest-rising vocabulary is evaluation vocabulary.** Data-driven
  term emergence (2025 vs Aug/Nov 2026) surfaces *fixed, evidence, frozen,
  budget, baseline, evaluated, matched, controlled* — abstracts are
  increasingly written around controlled comparisons. (Caveat: abstract
  length also grew ~12% in words, and writing-style change is a confound.)
- **stat.ML is not a separate silo.** 100% of sampled stat.ML-primary papers
  are cross-listed and 587/600 also list cs.LG. That overlap is exactly
  where the classifier struggles (below).

![Theme emergence](charts/theme_emergence.svg)

## The ML problem: auto-tagging under drift

**Stakeholder decision:** a research-intelligence / triage team wants to
auto-tag incoming papers by primary category, sending only uncertain ones to
human reviewers. The questions: how accurate is auto-tagging on *future*
papers, and what coverage do we get at 95% precision?

**Design (temporal, no leakage):** fit on papers before 2026-01, choose the
auto-tag threshold on 2026H1 validation, retrain on everything before
2026-07, test on Aug/Nov 2026 papers (n=750, balanced across categories).

| Model | Validation macro-F1 | Test macro-F1 | Test accuracy | ECE |
|---|---|---|---|---|
| TF-IDF (1–2 grams) + logistic regression | 0.665 | 0.651 | 0.659 | 0.077 |
| **MiniLM embeddings + logistic regression** | **0.691** | **0.667** | **0.671** | **0.063** |

- Embeddings beat TF-IDF by **+1.6pp macro-F1** on future papers and are
  better calibrated, but the gap is modest — category language is heavily
  keyword-driven.
- **Per-class F1 (MiniLM):** cs.CV 0.84, stat.ML 0.78, cs.CL 0.68, cs.LG
  0.53, cs.AI 0.51. The confusion is structural, not noise: cs.AI papers
  scatter into cs.CL/cs.LG, and cs.LG ↔ stat.ML is the biggest single
  confusion pair — mirroring the cross-listing overlap above. Primary
  category is partly an authorial choice, so there is an irreducible
  ceiling well below 100%.
- **Auto-tagging trade-off:** the threshold chosen on validation for 95%
  precision (0.94 for MiniLM) covered only **18.7%** of test papers at
  **92.1%** realised precision — drift eroded both coverage quality and
  precision. At a 0.80 threshold, coverage rises to 44% at 85.8% precision.
  **Recommendation:** do not promise 95%-precision auto-tagging for this
  taxonomy; either accept ~86% precision at ~44% coverage with spot-checks,
  or use the model as a *suggestion* ranker for human taggers (top-1 is
  right 67% of the time and errors are usually a plausible neighbouring
  category).

![Confusion matrix](charts/confusion_matrix.svg)
![Auto-tagging coverage vs precision](charts/coverage_curve.svg)

Full metrics: [`reports/metrics.json`](reports/metrics.json) ·
Model card: [`docs/model-card.md`](docs/model-card.md)

## Architecture

```
arXiv API (CC0 metadata, 1 req/3s)
  └─ scripts/fetch_snapshot.py     monthly counts (exact) + stratified sample
       └─ data/raw/ (gitignored)   snapshot manifest records every query
            └─ research_trends.pipeline
                 ├─ DuckDB SQL      YoY growth
                 ├─ Polars          theme shares, rising terms, collaboration
                 ├─ scikit-learn    TF-IDF baseline
                 ├─ fastembed       MiniLM (ONNX) embeddings + logistic reg.
                 └─ matplotlib      SVG charts
  ├─ app/streamlit_app.py          trends / themes / paste-an-abstract demo
  └─ research_trends.api           FastAPI /classify, /trends/*
```

## Data

- **Monthly counts:** exact `totalResults` per category per month,
  Jan 2025–Dec 2026 (Dec 2026 month-to-date, flagged partial and excluded
  from growth/charts). Counts include cross-listed papers, so categories
  overlap — do not sum them.
- **Paper sample:** 3,000 papers, 600 per category, from anchor months
  Feb/May/Aug/Nov 2025+2026, filtered to primary category. Balanced by
  design (not population-weighted), so theme shares describe the sample,
  not all of arXiv. See [`docs/data-dictionary.md`](docs/data-dictionary.md).
- **License:** arXiv descriptive metadata is CC0. PDFs are never
  redistributed; records link to abstract pages.

## Run it

```bash
pip install -e ".[dev,embeddings,dashboard]"
pytest -q                                   # 7 tests
streamlit run app/streamlit_app.py          # dashboard + classifier demo
uvicorn research_trends.api:app --port 8000 # API: POST /classify
python scripts/fetch_snapshot.py            # refresh the snapshot (~10 min, rate-limited)
python -m research_trends.pipeline          # rebuild tables, charts, metrics
docker build -t research-trends . && docker run -p 8000:8000 research-trends
```

The dashboard/API train the TF-IDF baseline on the committed demo sample
(`data/sample_papers.csv`, 2,000 papers) so they run with no downloads; set
`RESEARCH_TRENDS_MODEL=embeddings` for the MiniLM model (downloads ~90 MB
ONNX model on first use, no API key).

Example:

```bash
curl -X POST localhost:8000/classify -H 'content-type: application/json' -d '{
  "title": "Diffusion models for image synthesis",
  "abstract": "We propose a diffusion model that generates high resolution
               images from text prompts, evaluated on image benchmarks."}'
# {"predicted_category":"cs.CV","confidence":0.9592,"auto_tag":true,...}
```

## Limitations

- Anchor-month sampling is a convenience sample within each month (submission
  order from a 20% offset), and the balanced design over-weights small
  categories (stat.ML) relative to arXiv as a whole.
- Theme detection is substring matching — transparent but crude ("agent"
  catches "agentic"; "rag " needs the trailing space). Rising-term analysis
  is confounded by abstract length/style change.
- One snapshot, five categories, English abstracts; primary category is a
  noisy, author-chosen label, which caps achievable F1.
- The embedding model is a general-purpose MiniLM, not fine-tuned; a
  domain-adapted encoder or full-text features would likely help cs.AI/cs.LG.

## Next steps

- Population-weight theme shares using monthly counts; add cs.RO/eess for
  embodied-AI coverage.
- Multi-label prediction (predict the full category set authors would list)
  instead of forcing one primary label.
- Monthly refresh + drift monitor: re-score the frozen model each month and
  alert when macro-F1 or calibration degrades past a threshold.
