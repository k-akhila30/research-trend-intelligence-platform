# Model card — paper primary-category classifier

## Task
Predict a paper's primary arXiv category (cs.AI / cs.LG / cs.CL / cs.CV /
stat.ML) from title + abstract, to support auto-tagging with human review of
low-confidence papers.

## Models compared
1. **Baseline:** TF-IDF (1–2 grams, 40k features, sublinear) + logistic
   regression (class-weighted).
2. **Advanced:** `sentence-transformers/all-MiniLM-L6-v2` embeddings via
   fastembed (ONNX, 384-d, no API key) + logistic regression.

## Evaluation design
Temporal split on a balanced 3,000-paper sample (600/category, anchor months
Feb/May/Aug/Nov 2025–2026, snapshot 2026-12-18):
fit < 2026-01 (n=1,500) → threshold selection on 2026H1 (n=750) → retrain
< 2026-07 (n=2,250) → test Aug/Nov 2026 (n=750). No future data in training;
the auto-tag threshold is chosen on validation only.

## Measured results (test period)
| Model | Macro-F1 | Accuracy | ECE | Coverage @ val-chosen 95%-precision threshold | Realised precision |
|---|---|---|---|---|---|
| TF-IDF + LR | 0.651 | 0.659 | 0.077 | 12.0% (thr 0.84) | 93.3% |
| MiniLM + LR | 0.667 | 0.671 | 0.063 | 18.7% (thr 0.94) | 92.1% |

Per-class F1 (MiniLM): cs.CV 0.84, stat.ML 0.78, cs.CL 0.68, cs.LG 0.53,
cs.AI 0.51. Validation macro-F1 was 0.665 / 0.691 respectively, so drift cost
roughly 1.4–2.4pp by the test period.

## Error analysis
Errors concentrate where the taxonomy itself overlaps: cs.LG ↔ stat.ML
(587/600 sampled stat.ML papers also list cs.LG) and cs.AI scattering into
cs.CL/cs.LG (cs.AI is the most common cross-listing target). These are
plausible neighbouring labels, not random mistakes — primary category is an
authorial choice, which imposes an irreducible error floor.

## Intended use / not intended
- **Intended:** triage suggestion and partial auto-tagging with a confidence
  threshold and human review; trend monitoring.
- **Not intended:** authoritative categorisation, or 95%-precision
  auto-tagging (measured coverage at that precision is under 19% and drift
  erodes it). Recalibrate the threshold on recent data before deployment.

## Limitations
Balanced anchor-month sample (not population-weighted); English title+abstract
only; general-purpose (not fine-tuned) embeddings; single snapshot — retrain
and re-threshold as new months arrive. Full numbers in `reports/metrics.json`.
