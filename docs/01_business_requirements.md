# Business Requirements — Marketing Mix Modeling (Bayesian)

## 1. Problem Statement
The marketing org spends across five channels (TV, Digital, Radio, Print, OOH). Last-touch attribution credits whatever clicked last — which is almost always Digital — so TV and OOH look starved while Digital looks magic. The CMO needs an **MMM** that respects (a) **adstock** (TV today still drives sales next week), (b) **saturation** (the 5th million in TV doesn't return what the first did), and (c) **market heterogeneity** (Dubai isn't Sharjah). Output: per-channel contribution, ROAS, and a recommended reallocation that maximizes expected sales within the same total budget.

## 2. Stakeholders

| Role | Interest | Success criterion |
|------|----------|-------------------|
| CMO | Right-size each channel | Reallocation defendable to Finance |
| Finance | Justify total marketing spend | Posterior CI bounds reported alongside point estimate |
| Channel leads | Don't lose budget unfairly | Attribution stable week-over-week |
| Data Engineering | Reproducible weekly pipeline | NUTS run < 15 min on CPU; OLS fallback < 1 min |

## 3. Business Objectives
1. Weekly-sales MAPE ≤ 7% on holdout markets.
2. Posterior 95% CI coverage ≥ 90% on the holdout.
3. Reallocation engine delivers ≥ 5% simulated sales lift at fixed total budget.
4. Per-channel ROAS table refreshed weekly.

## 4. KPIs

| KPI | Definition | Target | Baseline |
|-----|-----------|--------|----------|
| MAPE | mean abs. % error on weekly sales | ≤ 7% | 18% (last-touch) |
| Channel-contribution stability | std-dev of weekly contribution % | low | high |
| Reallocation lift | simulated lift vs current allocation | ≥ 5% | 0% |
| 95% CI coverage | % of held-out weeks inside 95% CI | ≥ 90% | n/a |

## 5. Scope
**In scope:** five paid channels, weekly cadence, 50 markets, 200 weeks of history.
**Out of scope:** organic / brand-equity decay, geo-experiments (separate project), multi-touch micro-conversion modeling.

## 6. Constraints & Assumptions
- **Stack:** statsmodels OLS for the Dataiku-friendly notebook track; PyMC + NUTS for the production hierarchical model when available.
- **Compute:** notebook track runs on CPU in < 1 min; PyMC track in < 15 min on CPU.
- **Data:** weekly aggregated spend by channel and market; no individual-level data.

## 7. Risks

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Adstock half-life mis-specified | Medium | High | Grid-search half-lives in [1, 8] weeks per channel |
| Reverse causality (sales drive spend) | Medium | High | Use lagged spend; recommend incrementality tests in the docs |
| Holiday/competitor confounds | High | Medium | Include `holidays_count`, `competitor_index` as controls |
| MMM treated as causal | High | Critical | Disclaimer surfaced in API + UI |

## 8. Timeline
- **Week 1** — Synthetic generator + EDA
- **Week 2** — OLS + adstock + Hill (notebook track)
- **Week 3** — PyMC hierarchical (production track)
- **Week 4** — API reallocation engine + UI
