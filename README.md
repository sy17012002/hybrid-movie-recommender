# Hybrid Movie Recommendation System

An end-to-end personalized ranking and evaluation lab for Data Science and Applied Science portfolios. The project is an offline academic prototype, not a production streaming recommender.

## Quick start (Python 3.11 or 3.12 recommended)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python benchmark.py --dataset synthetic
python -m streamlit run app.py
```

On macOS/Linux activate with `source .venv/bin/activate`. The synthetic data mode is useful for smoke testing and demoing the UI but **is not MovieLens performance evidence**.

## Real data (MovieLens latest-small)

Download directly from the University of Minnesota GroupLens project:

```bash
python benchmark.py --dataset movielens --download --k 10
```

Alternatively extract `ratings.csv` and `movies.csv` from https://files.grouplens.org/datasets/movielens/ml-latest-small.zip into `data/ml-latest-small/` yourself. The code records the file hashes for repeatable local benchmarks. No GroupLens data is redistributed in this repository. Read and comply with the dataset README/license. The official latest-small release is described at https://grouplens.org/datasets/movielens/latest/; it is a development dataset, not a suitable basis for claiming peer-reviewed results.

When the data is available the dashboard defaults to MovieLens. If unavailable, it defaults to explicitly labeled synthetic data. The source does not silently fall back during a requested real-data benchmark.

## Optional neural model

For the PyTorch neural collaborative filtering model, install the optional dependencies and run:

```bash
python -m pip install -r requirements-neural.txt
python benchmark.py --dataset movielens --neural --epochs 8 --k 10
```

In the dashboard enable the neural model in the sidebar. CPU is used; full MovieLens tuning may take longer because each candidate model ranks the whole unseen catalog. Python 3.11/3.12 is recommended for package compatibility. Neural CF source code is provided, but the PyTorch test passed in Google Cloud Shell with CPU PyTorch 2.16.0.

## Architecture

```
ratings.csv + movies.csv
     |
validate schemas / IDs / rating ranges / duplicate pairs
     |
per-user chronological split (60% train / 20% validation / 20% test,
integer rounding; users with fewer than 5 interactions stay train-only)
     |
popularity  | genre TF-IDF  | item-based CF | truncated SVD | optional Neural CF
     |
normalize model scores and tune nonnegative blend weights on validation NDCG
     |
refit using train + validation; evaluate once on held-out test
     |
ranking metrics, catalog coverage, ablation report, dashboard
```

### Models and why they are different

- **Popularity:** counts positive train interactions. Establishes a simple non-personalized baseline and cold-start fallback.
- **Content-based filtering:** uses scikit-learn TF-IDF over genres. Average genre vectors of previously liked movies form a user profile. Similarity to those items scores unseen titles.
- **Item collaborative filtering:** SciPy sparse matrix holds positive user-item interactions. The item rows are L2-normalized interaction profiles; their mean for liked items is compared with all items.
- **Latent factors (Truncated SVD):** scikit-learn decomposes the sparse implicit feedback matrix into low-rank user/item factors. The dot product is a relative ranking score, not a calibrated rating.
- **Neural CF (optional):** PyTorch learns user/item embeddings and an MLP for binary feedback via seeded sampled unobserved items and BCE loss. Unobserved items are not necessarily dislikes. Training uses only fitted interactions; sampled negatives may include unknown future positives. Cold-start falls back to popularity.
- **Hybrid:** maps scores to per-user [0,1] by min-max scaling and learns blend weights through a discrete simplex grid (step 0.25) maximizing validation NDCG. Tie-breaks use recall, then precision. A zero-weight model is excluded rather than artificially forced into the blend.

## Scientific evaluation

- Positive feedback: rating >= 4. All already observed ratings (including low ratings) are excluded from recommendations.
- Use one temporal split per user, ordered by timestamp and movie ID as deterministic tie-break. This is not a globally chronological split (future interactions from another user may remain in train); no causal claim is made.
- The held-out true relevant set is all positive test interactions. Evaluate only users with at least one positive held-out item and known train history; report excluded users.
- Rank the full unseen catalog (not a sampled test candidate set). Use deterministic movie-ID tie-breaking.
- Report macro-averaged Precision@K, Recall@K, NDCG@K, MRR@K, hit rate and catalog coverage. Ranking latency is cached-score sorting time only, not end-to-end serving latency.
- Compare each component against the validation-selected blend; remove each active component in turn (renormalizing remaining weights) as an ablation. If validation selects only one model, report the equal-weight comparison and do not invent ablations.
- No RMSE: this experiment predicts implicit ranking relevance, not explicit rating values.
- The synthetic fixture is generated from taste clusters with 90 users, 220 fictitious items and 3,150 interactions. It is deliberately simple. Do not use it as evidence of real-world superiority.
- No statistical significance claims or external validation. A single split is a baseline; an Applied Scientist extension would repeat across seeds/time splits and estimate paired confidence intervals, compare a stronger learned model, and measure group/cold-start performance.

## Data science skills

| Skill | Implemented in |
| --- | --- |
| Pandas | schema checks, grouping, merging, chronological partitioning, metrics tables, EDA |
| NumPy | reproducible RNG, profile operations, score normalization, ranking, precision/recall/NDCG |
| SciPy | sparse feedback matrix |
| scikit-learn | TF-IDF, L2 normalization, truncated SVD |
| Matplotlib / Seaborn | benchmark plot and EDA |
| PyTorch | optional MLP and embedding model (verified in Cloud Shell) |
| Streamlit | dashboard for live model selection, metrics, ablation, EDA and recommendation controls (tested with synthetic and MovieLens data) |

## Tests

```bash
python -m unittest discover -s tests -v
```

Tests cover schema validation, duplicate rejection, temporal split integrity, exclusion of seen items, determinism, cold start, metric math, invalid weights, the benchmark path, and optional neural smoke test. See `artifacts/test_log.txt` for the initial local run and `artifacts/movielens_verification.md` for the subsequent all-pass Cloud Shell verification. Core tests run without PyTorch or Streamlit.

## Outputs

- `artifacts/synthetic_benchmark.json` — actual local benchmark output
- `artifacts/synthetic_metrics.csv` — actual held-out synthetic scores
- `artifacts/synthetic_ndcg.png` — chart generated by running the synthetic benchmark (not committed)
- `artifacts/test_log.txt` — initial local unit test log (neural test skipped locally; subsequently passed in Cloud Shell)

The real benchmark generates a separate `movielens_benchmark.json`, `movielens_metrics.csv` and chart. Adding neural CF appends the suffix `_neural`. Never copy the synthetic numbers into a resume as MovieLens scores.

## Source layout

- `recommender/data.py`: source and split
- `recommender/models.py`: CPU scoring and hybrid inference
- `recommender/neural.py`: optional neural model
- `recommender/evaluation.py`: metrics, tuning and held-out evaluation
- `benchmark.py`: reproducible CLI benchmark
- `app.py`: Streamlit UI

## Interview explanation

"I built a recommendation benchmark with a popularity baseline, content similarity, collaborative filtering and latent factors. I split each user's interactions chronologically. To avoid choosing scores on my final test data, I selected the blend weights on validation NDCG, then refit on train plus validation and evaluated the untouched test. I measured ranking quality and catalog coverage and ran leave-one-component-out experiments. The hybrid is not guaranteed to beat every baseline, so I report actual results rather than claiming a win."

For an Applied Scientist interview, explain why a validation-selected ensemble can lose to one baseline on test, how missing interactions complicate evaluation, how score normalization affects mixing, and why random negatives may not be true negatives.


## Verified MovieLens results (December 24, 2026)

100,836 ratings, 9,742 movies, 610 users; 591 eligible held-out test users. All 11 unit tests passed in Python 3.12.3, including the PyTorch test. Streamlit AppTest passed on synthetic and real MovieLens data. See [verification results](artifacts/movielens_verification.md) for measured metrics and limitations.
