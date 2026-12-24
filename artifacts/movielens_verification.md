# MovieLens verification (2026-12-24)

Actual execution observed in Google Cloud Shell using Python 3.12.3, Streamlit 1.69.0, scikit-learn 1.10.0, NumPy 2.5.5, pandas 3.1.2 and CPU PyTorch 2.16.0. No cloud service was deployed.

## Data and protocol

MovieLens latest-small downloaded from the official GroupLens host via a trusted certificate bundle. 100,836 ratings, 9,742 movies, 610 users. Per-user chronological split: 60,956 train, 19,940 validation, 19,940 test. 591 eligible test users. Rating >= 4 denotes positive feedback. Ranking is over all unseen items. Validation selects blend weights and the final evaluation is on held-out test data.

## Observed results

| Model | NDCG@10 | Recall@10 |
| --- | ---: | ---: |
| Popularity | 0.078346 | 0.051269 |
| Content-based TF-IDF | 0.010489 | 0.009990 |
| Item collaborative filtering | 0.105965 | 0.084337 |
| Truncated SVD | 0.117093 | 0.091178 |
| Neural collaborative filtering (8 epochs) | 0.070210 | 0.050082 |
| Hybrid without neural component | 0.115157 | 0.090832 |
| Hybrid with neural component | 0.121826 | 0.093141 |

Neural hybrid validation-selected weights: item CF 0.50, SVD 0.25, neural CF 0.25, with zero weight for the other components. Neural hybrid elapsed benchmark time 97.3 seconds. Classical benchmark elapsed time 27.6 seconds.

Ablations (neural hybrid NDCG@10):
- Without item CF: 0.117457
- Without SVD: 0.107287
- Without neural CF: 0.119107

All 11 unit tests passed (including the optional neural test); runtime 4.134 seconds. Automated Streamlit AppTest passed on synthetic data and model switching, and MovieLens data and metric switching. The dashboard emitted a non-blocking Streamlit deprecation warning for use_container_width.

This is a single temporal per-user split; the results do not establish statistical significance or production performance. The hybrid improves upon popularity and SVD on this split, not universally. The standalone neural model does not outperform SVD. Dataset files are not redistributed.

This summary transcribes observed Cloud Shell output; it is not a raw execution log. Reproduce with the steps in README.md.
