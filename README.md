# Marketing Mix Modeling — Bayesian Hierarchical (with Adstock + Saturation)

> **Where did the sales actually come from?** A hierarchical MMM across 50 markets × 200 weeks × 5 channels, with adstock decay, Hill saturation, and a budget-reallocation engine that respects diminishing returns.

![Python](https://img.shields.io/badge/python-3.11-blue) ![PyMC](https://img.shields.io/badge/PyMC-5.x-purple) ![FastAPI](https://img.shields.io/badge/FastAPI-0.110-009688) ![License](https://img.shields.io/badge/license-MIT-green)

## Why this project
- Last-touch attribution lies. MMM, done properly with **adstock + saturation + market-level partial pooling**, is the only way to compare TV (heavy carryover, slow saturation) with Digital (fast decay, fast saturation) without picking the channel you already liked.
- Two modeling tracks: a **statsmodels OLS + manual transforms + bootstrap CI** version that runs in any Dataiku DSS instance, and a **PyMC hierarchical** version with NUTS sampling for the production estimate when the dependency is available.
- Output: per-channel contribution, ROAS, and a recommended reallocation that maximizes simulated sales within a fixed total budget.

## Table of contents
- [Business Requirements](./docs/01_business_requirements.md)
- [Feasibility Study](./docs/02_feasibility_study.md)
- [Methodology — Adstock + Hill saturation + hierarchical Bayes](./docs/03_methodology.md)
- [Evaluation Plan](./docs/04_evaluation.md)
- [Data card](./data/data_card.md) · [Data sources](./data/data_sources.md)
- [Notebooks](./notebooks/) · [Source](./src/mmm_bayes/) · [API](./api/main.py) · [UI](./ui/app/page.tsx)

## Headline results (target)

| Metric | Last-touch | OLS + adstock | Hierarchical Bayes (target) |
|---|---|---|---|
| MAPE on weekly sales | 18% | 9% | **6%** |
| Channel-contribution stability (week-over-week σ) | high | medium | **low** |
| Reallocation lift on holdout | n/a | +4% | **+8%** |
| Posterior 95% CI coverage | n/a | n/a | **≥ 90%** |

## Quickstart

```bash
pip install -e ".[dev]"
python -m mmm_bayes.data           # 50 markets × 200 weeks = 50,000 rows
jupyter lab notebooks/             # 01_eda → 02_features → 03_model → 04_eval
uvicorn api.main:app --reload      # FastAPI on :8000
cd ui && npm install && npm run dev
```

## Stack
Python · pandas · numpy · scipy · **statsmodels** (Dataiku-friendly fallback) · **PyMC** (hierarchical, optional) · matplotlib · seaborn · FastAPI · Next.js · Tailwind

## Author
Asad — MADS @ University of Michigan · Dubai HR
