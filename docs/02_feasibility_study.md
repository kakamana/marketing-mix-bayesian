# Feasibility Study — MMM (Bayesian)

## 1. Data feasibility

### Synthetic panel
- **Generator:** `src/mmm_bayes/data.py` — 50 markets × 200 weeks × 5 channels = 50,000 row-channel observations, exposed as 10,000 weekly rows × 5 spend columns.
- **Why synthetic:** real MMM data is highly confidential per advertiser. The generator is built from explicit assumptions about adstock half-lives, Hill EC50/slope, and market-level intercepts — so the model can be benchmarked against ground truth.

### Generative model in the data
$$
S_{m,t} = \alpha_m + \sum_k \beta_k \cdot \text{Hill}\big(\text{Adstock}(x_{k,m,t}; \lambda_k); \mu_k, n_k\big) + \gamma_1 \text{holidays}_{m,t} + \gamma_2 \text{competitor}_{m,t} + \epsilon_{m,t}
$$

Holding out: market intercepts $\alpha_m$, adstock half-lives $\lambda_k$, Hill EC50 $\mu_k$, slope $n_k$, channel coefficients $\beta_k$.

## 2. Technical feasibility

| Component | Choice | Why |
|-----------|--------|-----|
| Notebook track | statsmodels OLS + manual transforms + bootstrap CI | Runs in any Dataiku DSS; fast |
| Production track | PyMC hierarchical + NUTS | Proper uncertainty + partial pooling |
| Reallocation | Scipy `minimize` over the response curve | Simple convex problem given diminishing returns |
| Serving | FastAPI | Same shape as portfolio |
| UI | Next.js + Tailwind | Sliders + waterfall + ROAS leaderboard |

## 3. Economic feasibility
| Line item | Monthly cost |
|-----------|--------------|
| 1× small container (API) | ~$8 |
| 1× compute container for weekly NUTS run | ~$20 |
| **Total** | **~$28/mo** |

A 5% reallocation lift on a mid-size advertiser ($10M/yr marketing) is $500k. Infra cost is rounding error.

## 4. Operational feasibility
- Weekly retraining: scheduled GH Action.
- Both tracks export the same JSON shape (channel contribution + ROAS + reallocation), so the orchestrator is model-agnostic.
- The API uses the OLS point estimate by default; the PyMC posterior is the upgrade path.

## 5. Ethical / legal feasibility
- No PII; aggregated weekly spend only.
- MMM is observational — disclaimer ships in API + UI: results are associative, validated periodically with **incrementality tests** (geo-holdout / matched-market tests).

## 6. Recommendation
**Go.** Two-track design keeps the notebook portable, the production model honest (NUTS posterior) and a reallocation surface that's defensible because it's grounded in explicit response curves.
