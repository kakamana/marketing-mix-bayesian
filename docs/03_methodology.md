# Methodology — Marketing Mix Modeling

The MMM is the composition of two well-known transforms applied to channel spend, fit either by OLS (notebook fallback) or by a PyMC hierarchical model with NUTS (production).

---

## 1. Adstock — geometric carryover

For channel $k$ with weekly spend series $x_{k,1}, x_{k,2}, \ldots$, the adstocked series is:

$$
\tilde{x}_{k,t} = x_{k,t} + \lambda_k \cdot \tilde{x}_{k,t-1}, \quad \lambda_k \in [0, 1).
$$

Half-life: $h_k = -\dfrac{\log 2}{\log \lambda_k}$. TV is high-carryover ($h \approx 4$ weeks); Digital is low ($h \approx 1$). We grid-search $\lambda_k$ per channel on the validation MAPE.

## 2. Hill saturation

The diminishing-returns curve:

$$
\text{Hill}(\tilde{x}; \mu, n) = \frac{\tilde{x}^n}{\mu^n + \tilde{x}^n}, \quad \tilde{x} \ge 0, \quad n > 0.
$$

$\mu$ is the **EC50** (the spend that produces half-max response). $n$ is the **slope** (Hill coefficient). For TV, $n$ is small (slow saturation); for Digital, $n$ is larger (fast saturation).

## 3. Sales response equation

$$
\hat{S}_{m,t} = \alpha_m + \sum_{k=1}^{K} \beta_k \cdot \text{Hill}_k\!\left(\text{Adstock}_k(x_{k,m,t})\right) + \gamma_1 \text{holidays}_{m,t} + \gamma_2 \text{competitor}_{m,t}
$$

with market-level intercept $\alpha_m$.

### Track A — OLS (Dataiku-friendly notebook fallback)
- Apply adstock + Hill with **fixed grid-searched** $(\lambda_k, \mu_k, n_k)$.
- Add `market` as a one-hot column (poor man's hierarchical).
- Fit with `statsmodels.OLS`.
- Bootstrap $B=300$ residuals to get 95% CI on $\beta_k$ and on per-channel contribution.

### Track B — PyMC hierarchical (production)
Hierarchical priors on $\alpha_m$:

$$
\alpha_m \sim \mathcal{N}(\mu_\alpha, \sigma_\alpha^2), \quad \mu_\alpha \sim \mathcal{N}(0, 5), \quad \sigma_\alpha \sim \text{HalfNormal}(2).
$$

Non-negative channel coefficients via `HalfNormal`:

$$
\beta_k \sim \text{HalfNormal}(\sigma_\beta), \quad \lambda_k \sim \text{Beta}(2, 2), \quad \mu_k \sim \text{HalfNormal}(\sigma_\mu), \quad n_k \sim \text{Gamma}(2, 1).
$$

Likelihood: $S_{m,t} \sim \mathcal{N}(\hat{S}_{m,t}, \sigma_S^2)$. NUTS sampler, 4 chains, 1500 tune, 1500 draw.

## 4. Per-channel contribution & ROAS

Given fitted parameters and observed spend $x_{k,m,t}$:

$$
\text{contrib}_{k,m,t} = \beta_k \cdot \text{Hill}_k\!\left(\text{Adstock}_k(x_{k,m,t})\right)
$$

$$
\text{ROAS}_k = \frac{\sum_{m,t} \text{contrib}_{k,m,t}}{\sum_{m,t} x_{k,m,t}}
$$

For PyMC: report posterior mean + 95% CI. For OLS: bootstrap CI.

## 5. Budget reallocation

Given a total weekly budget $B = \sum_k x_k^{(0)}$ (averaged per market), find:

$$
\max_{x_1, \ldots, x_K} \sum_k \beta_k \cdot \text{Hill}_k(x_k) \quad \text{s.t.} \quad \sum_k x_k = B, \quad x_k \ge 0.
$$

This is a smooth concave problem (Hill is concave for $n \le 1$ over $[0, \mu]$ region; we constrain to monotone diminishing returns). Solved with scipy SLSQP. Result: a per-channel recommended reallocation.

**Caveat:** the optimizer assumes the response curve is locally accurate — extrapolating far above historical max-spend is risky. The API returns the recommendation alongside an "extrapolation flag" if any channel goes > 1.5× its historical max.

## 6. Evaluation metrics
| Metric | Formula | Note |
|--------|---------|------|
| MAPE | $\frac{1}{n}\sum |y - \hat{y}| / |y|$ | headline |
| 95% CI coverage | % of held-out weeks where $y \in [q_{2.5}, q_{97.5}]$ | uncertainty calibration |
| ROAS stability | std of weekly ROAS estimates | week-over-week |
| Reallocation lift | simulated sales delta at fixed B | business value |

## 7. References
- Jin, Wang, Sun, Chan, Koehler, *Bayesian Methods for Media Mix Modeling with Carryover and Shape Effects* (Google), 2017.
- Hanssens, Parsons, Schultz, *Market Response Models*, 2nd ed.
- Chan & Perry, *Challenges and Opportunities in Media Mix Modeling*, Google, 2017.
- Salvatier, Wiecki, Fonnesbeck, *PyMC: A Probabilistic Programming Framework*, 2016.
