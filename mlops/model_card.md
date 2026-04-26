# Model Card — Marketing Mix Modeling (Bayesian)

## Intended use
Decision support for media-mix planning: per-channel contribution, ROAS, and a recommended weekly reallocation. **Always pair with incrementality tests** (geo-holdout, matched-market) before committing budget.

## Training data
50 markets × 200 weeks synthetic panel (`src/mmm_bayes/data.py`, seed=42). Five paid channels.

## Two model tracks
- **OLS + adstock + Hill + market dummies + bootstrap CI** — the Dataiku-friendly notebook track. Default production model.
- **PyMC hierarchical with NUTS** — production upgrade when `pymc` is installed; partial pooling on market intercepts and proper posterior intervals.

## Metrics (held-out 30 weeks × 50 markets, populate after training)
| Metric | Target |
|--------|--------|
| MAPE | ≤ 7% |
| 95% CI coverage (PyMC track) | ≥ 90% |
| Reallocation lift | ≥ 5% |
| ROAS week-over-week std | low (track A) → lower (track B) |

## Limitations
- **Synthetic data:** the channel response shapes are tuned to be realistic but the absolute ROAS values are illustrative.
- **Observational, not causal.** MMM never sees the counterfactual spend. The reallocation engine extrapolates the response curve — extrapolation flag fires when any channel goes > 1.5× historical max.
- **No brand-equity / organic decay term in v1.**

## Ethical considerations
- Not a customer-facing model — no PII, no fairness concerns at the individual level.
- Disclaimer ships with every API response: incrementality tests required before budget commit.

## Retraining
- Weekly scheduled GH Action.
- Trigger early retrain on MAPE > 10% rolling 4 weeks.

## Ownership
- On-call DS: Asad
