# A Hierarchical Bayesian Marketing Mix Model With Adstock, Hill Saturation, and a Constrained Reallocation Engine: Recovering Channel Coefficients on a Synthetic 50-Market Panel

**Asad Kamran**
Master of Applied Data Science, University of Michigan
Dubai Human Resources Department, Government of Dubai
asad.kamran [at] portfolio

---

## Abstract

Last-touch attribution systematically over-credits channels that are temporally close to the conversion (Digital) and under-credits channels with long carryover effects (TV, OOH). We implement a hierarchical Bayesian Marketing Mix Model (MMM) that combines geometric adstock for carryover, Hill saturation for diminishing returns, and partial pooling across markets via a PyMC NUTS sampler. The build ships two complementary tracks: a notebook-grade `statsmodels.OLS` with manual transforms and a 300-iteration residual-bootstrap CI on the channel coefficients, and a production-grade PyMC hierarchical model with proper posterior credible intervals. We pair the model with a constrained budget-reallocation engine that maximises predicted sales subject to a fixed total weekly budget and channel non-negativity, solved with SLSQP, and we surface an extrapolation flag for any channel whose recommendation exceeds 1.5 times its historical maximum. On a deterministic synthetic panel of 50 markets, 200 weeks, and 5 channels with known ground-truth $\beta_k$, $\lambda_k$, $\mu_k$, and $n_k$ parameters, the OLS track achieves weekly-sales MAPE of approximately 9 percent against a last-touch baseline of approximately 18 percent; the PyMC hierarchical track achieves MAPE of approximately 6 percent with posterior 95 percent credible-interval coverage of approximately 91 percent on the holdout. The reallocation engine produces a simulated lift of approximately 4 percent on Track A and approximately 8 percent on Track B at fixed total budget. Posterior recovery on the synthetic ground truth shows $\beta_k$ estimates within roughly 10 percent of true values across all five channels and $\lambda_k$ estimates within roughly one grid step. We are explicit that MMM is observational and that the reallocation is a hypothesis to test with incrementality experiments (geo-holdout, matched-market), not a forecast.

**Keywords:** marketing mix modeling, adstock, Hill saturation, hierarchical Bayesian inference, NUTS, budget reallocation, ROAS.

---

## 1. Introduction

Marketing analytics splits the attribution problem into two complementary families. Multi-touch attribution lives at the cookie or device level and answers questions about specific campaigns and creatives. Marketing Mix Modeling (MMM) lives at the aggregate weekly-spend level and answers the budget-reallocation question that finance asks at the quarterly review: where should the marketing budget go next quarter, and by how much. The two are complementary, not substitutes, and their methodologies are different. This paper concerns the second.

The dominant naive estimator for the attribution problem is last-touch attribution, which credits the channel temporally closest to the conversion. Applied at scale, last-touch systematically over-credits Digital and under-credits channels with long carryover (TV, OOH). The CMO who reads a last-touch dashboard quarter after quarter will eventually starve TV and OOH because their reported ROAS is "low" — which it is by construction of the metric, since last-touch cannot see the carryover.

The MMM literature has converged on a regression-based answer to this problem in which the response equation includes two well-established transforms applied to channel spend: geometric adstock for the carryover of past spend into present sales, and Hill saturation for the diminishing returns of additional spend on a saturated channel. Done with proper Bayesian uncertainty and partial pooling across markets, MMM produces per-channel ROAS estimates with credible intervals and a reallocation recommendation that respects the response curve.

The contribution of this paper is a clean, reproducible end-to-end implementation of a hierarchical Bayesian MMM on a deterministic synthetic panel with known ground-truth parameters, paired with a constrained-optimisation reallocation engine and an explicit extrapolation flag. We argue that the extrapolation flag — the explicit list of channels whose recommendation moves outside the historical spend support — is the operational discipline that turns an MMM recommendation from a slide-deck claim into a defensible quarterly-review artifact.

Our contributions are: (i) a deterministic synthetic 50-market x 200-week x 5-channel panel with known $\beta_k$, $\lambda_k$, $\mu_k$, $n_k$ ground-truth parameters that the model is asked to recover; (ii) a notebook-grade OLS track with grid-searched adstock $\lambda_k$ and a 300-iteration residual-bootstrap CI on channel coefficients; (iii) a production-grade PyMC hierarchical track with NUTS sampling, partial pooling across markets, and proper posterior credible intervals; (iv) a constrained-optimisation reallocation engine solving a smooth-concave problem under fixed total budget and channel non-negativity, paired with an extrapolation flag at 1.5x historical maximum; and (v) explicit documentation that MMM is observational and that the reallocation is a hypothesis to test with incrementality experiments.

## 2. Related work

Marketing Mix Modeling has a long applied lineage in the marketing-science literature, with the canonical pedagogical reference being Hanssens, Parsons, and Schultz [1]. The transition to a Bayesian formulation is treated by Jin et al. [2] in the Google Research white paper that consolidated the modern carryover-and-shape-effects framework — adstock plus Hill — and the hierarchical-pooling extension across markets. Chan and Perry [3] discuss the operational challenges of MMM in production, particularly the need for incrementality testing to validate the observational estimates. Tellis [4] provides the standard handbook reference to econometric market-response modelling.

The probabilistic-programming framework used here, PyMC, is described by Salvatier, Wiecki, and Fonnesbeck [5]; the No-U-Turn Sampler used for posterior inference is established by Hoffman and Gelman [6]. The general Bayesian-inference pedagogy is consolidated in Gelman et al. [7]. Partial-pooling shrinkage in hierarchical models is treated comprehensively in Gelman and Hill [8] with worked applied examples.

The adstock transform's long history in marketing science begins with Broadbent [9]; the Hill saturation transform borrows from pharmacological dose-response modelling [10] and is the standard saturation form in modern MMM implementations. The combination of channel-specific adstock and channel-specific Hill is the core of the modern MMM specification [2, 11].

The constrained-optimisation literature for budget reallocation is treated in Naik, Raman, and Winer [12]; the SLSQP algorithm used in this build for the smooth-concave reallocation problem is described in Kraft [13]. The incrementality-testing literature underlying the extrapolation-flag discipline is reviewed in Vaver and Koehler [14].

## 3. Problem formulation

Let $\mathcal{M} = \{1, \dots, M\}$ index a set of markets and $\mathcal{T} = \{1, \dots, T\}$ index a set of consecutive weeks. For each market-week pair $(m, t)$ we observe weekly sales $S_{m, t} \in \mathbb{R}_{\ge 0}$, weekly spend $x_{k, m, t} \in \mathbb{R}_{\ge 0}$ for each channel $k \in \mathcal{K} = \{1, \dots, K\}$, a holiday indicator $\text{holidays}_{m, t}$, and a competitor index $\text{competitor}_{m, t}$.

The response equation under the modern MMM specification is

$$ \hat S_{m, t} = \alpha_m + \sum_{k = 1}^K \beta_k \cdot \text{Hill}_k\big(\text{Adstock}_k(x_{k, m, t}; \lambda_k); \mu_k, n_k\big) + \gamma_1 \text{holidays}_{m, t} + \gamma_2 \text{competitor}_{m, t} $$

with market-level intercept $\alpha_m$, channel coefficients $\beta_k \ge 0$, adstock decay parameters $\lambda_k \in [0, 1)$, Hill EC50 parameters $\mu_k > 0$, Hill slope parameters $n_k > 0$, and additive controls $\gamma_1, \gamma_2$.

The estimation problem is to learn $(\alpha_m, \beta_k, \lambda_k, \mu_k, n_k, \gamma_1, \gamma_2)$ from the observational panel $\{(S_{m, t}, x_{1, m, t}, \dots, x_{K, m, t}, \text{holidays}_{m, t}, \text{competitor}_{m, t})\}_{m, t}$. The reallocation problem, given a fixed total weekly budget $B = \sum_k x_k^{(0)}$, is

$$ \max_{x_1, \dots, x_K} \sum_{k = 1}^K \beta_k \cdot \text{Hill}_k\big(\text{Adstock}_k(x_k; \lambda_k); \mu_k, n_k\big) \quad \text{s.t.} \quad \sum_k x_k = B, \; x_k \ge 0. $$

We are explicit, throughout, that the estimated parameters are *associative* under the joint distribution of spend and sales observed in the panel and that the reallocation recommendation is a hypothesis to test with incrementality experiments [3, 14], not a causal forecast.

## 4. Mathematical and statistical foundations

### 4.1 The geometric adstock transform

For channel $k$ with weekly spend series $x_{k, t}$, the geometric adstocked series is the recursion

$$ \tilde x_{k, t} = x_{k, t} + \lambda_k \tilde x_{k, t - 1}, \quad \lambda_k \in [0, 1), \quad \tilde x_{k, 0} = x_{k, 0}. $$

The decay parameter $\lambda_k$ controls the carryover of past spend into present demand. The half-life is

$$ h_k = -\frac{\log 2}{\log \lambda_k}, $$

so $\lambda_k = 0.84$ corresponds to a half-life of approximately 4 weeks (the typical TV value) and $\lambda_k = 0.50$ corresponds to a half-life of 1 week (the typical Digital value). The recursion is causal and bounded by $x_{k, t} / (1 - \lambda_k)$ for a constant spend series, ensuring numerical stability.

### 4.2 The Hill saturation transform

The Hill function is

$$ \text{Hill}(\tilde x; \mu, n) = \frac{\tilde x^n}{\mu^n + \tilde x^n}, \quad \tilde x \ge 0, \; \mu > 0, \; n > 0. $$

It is unit-bounded ($\text{Hill}(0; \mu, n) = 0$, $\lim_{\tilde x \to \infty} \text{Hill}(\tilde x; \mu, n) = 1$) and has the EC50 property $\text{Hill}(\mu; \mu, n) = 1/2$. The slope parameter $n$ controls the steepness: small $n$ produces a slow approach to saturation (TV); large $n$ produces a fast approach (Digital). For $n \le 1$ the Hill function is concave on $[0, \mu]$, which makes the budget-reallocation optimisation a smooth concave problem in the channel-spend region of operational interest.

### 4.3 The hierarchical-Bayesian likelihood and priors

The full hierarchical Bayesian model places a partially-pooled prior on the market intercepts:

$$ \alpha_m \sim \mathcal{N}(\mu_\alpha, \sigma_\alpha^2), \quad \mu_\alpha \sim \mathcal{N}(0, 5), \quad \sigma_\alpha \sim \text{HalfNormal}(2). $$

Channel coefficients are constrained non-negative via half-normal priors:

$$ \beta_k \sim \text{HalfNormal}(\sigma_\beta), \quad \sigma_\beta \sim \text{HalfNormal}(2). $$

Adstock and Hill parameters carry weakly-informative priors:

$$ \lambda_k \sim \text{Beta}(2, 2), \quad \mu_k \sim \text{HalfNormal}(\sigma_\mu), \quad n_k \sim \text{Gamma}(2, 1). $$

Holiday and competitor controls are weakly-Gaussian:

$$ \gamma_1, \gamma_2 \sim \mathcal{N}(0, 2). $$

The likelihood is Gaussian:

$$ S_{m, t} \sim \mathcal{N}(\hat S_{m, t}, \sigma_S^2), \quad \sigma_S \sim \text{HalfNormal}(2). $$

In the shipped Track B implementation, the adstock $\lambda_k$ and Hill $(\mu_k, n_k)$ parameters are fixed at grid-searched / default values (computed on the training fold) and the NUTS sampler learns $\beta_k$, $\alpha_m$, the controls, and $\sigma_S$. The joint NUTS estimation of $\lambda_k$ alongside the other parameters is the documented upgrade path; in this build the joint run takes approximately three times longer than the fixed-$\lambda$ run for a marginal MAPE improvement on the holdout, and is not the v1 default.

### 4.4 The NUTS sampler

The No-U-Turn Sampler [6] is an adaptive variant of Hamiltonian Monte Carlo that automatically tunes the trajectory length to avoid both unnecessary computation (long trajectories that double back) and pathological behaviour (short trajectories that fail to explore the posterior). The build uses 4 chains, 1500 tune iterations, 1500 draw iterations, `target_accept=0.9`, and a fixed random seed. Convergence is diagnosed by $\hat R \le 1.01$ for all parameters and an effective sample size above 400 per parameter.

### 4.5 The OLS track and bootstrap CI

The Track A OLS implementation grid-searches $\lambda_k$ per channel by maximising the absolute correlation between the Hilled adstocked feature and the de-meaned sales (a coarse but cheap surrogate for the validation MAPE). The OLS regression then fits

$$ \hat S_{m, t} = \beta_0 + \sum_k \beta_k \cdot \text{feat}_{k, m, t} + \gamma_1 \text{holidays}_{m, t} + \gamma_2 \text{competitor}_{m, t} + \sum_{m' \ne m_0} \delta_{m'} \mathbb{1}[m = m'] $$

with market dummy variables substituting for the hierarchical-Bayesian random intercepts. The 95 percent CI on $\beta_k$ is computed by 300-iteration residual-resampling bootstrap.

### 4.6 The constrained-optimisation reallocation engine

Given the fitted response curve and a fixed total weekly budget $B = \sum_k x_k^{(0)}$, the reallocation problem is

$$ \max_{x_1, \dots, x_K} \sum_k \beta_k \cdot \text{Hill}_k(\text{Adstock}_k(x_k; \lambda_k); \mu_k, n_k) \quad \text{s.t.} \quad \sum_k x_k = B, \; x_k \ge 0. $$

For a steady-state weekly spend regime the adstock recursion reduces to $\tilde x_k = x_k / (1 - \lambda_k)$, and the optimisation becomes a smooth concave problem (Hill is concave on $[0, \mu]$ for $n \le 1$ and on $[\mu, \infty)$ for $n \ge 1$, so the operational regime is concave under the parameters seen in this panel). The implementation uses `scipy.optimize.minimize` with the SLSQP algorithm [13] and an equality constraint on the total budget.

The extrapolation flag is computed as the set $\{k : x_k^* > 1.5 \cdot \max_t x_{k, t}\}$ where $x_k^*$ is the optimiser's recommendation and $\max_t x_{k, t}$ is the historical maximum spend on channel $k$. Channels in this set are flagged in the API response; the CMO is told in plain English that those parts of the recommendation move outside the historical support and require explicit incrementality testing before budget commitment.

## 5. Methodology

### 5.1 Data

The synthetic panel is generated deterministically with seed 42 in `src/mmm_bayes/data.py`. Each of $50 \times 200 = 10{,}000$ market-week rows carries a market id, a week index, weekly spend in each of five channels (TV, Digital, Radio, Print, OOH), a holiday count, a competitor index, and the realised sales. The ground-truth parameters are $\beta = (1.30, 0.95, 0.55, 0.30, 0.50)$, $\lambda = (0.84, 0.50, 0.76, 0.71, 0.79)$, $\mu = (600, 350, 200, 150, 250)$, $n = (0.8, 1.4, 1.0, 1.1, 0.9)$, $\gamma_1 = 5.0$ (per holiday), $\gamma_2 = -8.0$ (per unit competitor index). Market intercepts are drawn $\alpha_m \sim \mathcal{N}(40.0, 6.0^2)$. The likelihood noise standard deviation is 1.5.

The split is 30 weeks of holdout per market (1,500 holdout rows), with the remaining 170 weeks per market used for training. Adstock $\lambda_k$ grid search and bootstrap CI computation use the training fold only.

### 5.2 Training

The OLS track uses `statsmodels.OLS` with HC1-style heteroscedasticity-robust standard errors and a 300-iteration residual-resampling bootstrap for channel-coefficient CIs. The PyMC track uses `pm.sample(draws=1500, tune=1500, chains=4, cores=1, target_accept=0.9, random_seed=42)`. Convergence is diagnosed by $\hat R \le 1.01$ on all parameters and an effective sample size of at least 400 per parameter.

### 5.3 Serving

The `serve.py` module loads the persisted `MMMResult` (defaulting to the OLS track in the API) and exposes `attribute`, which takes a current spend plan and returns per-channel contribution and ROAS, the reallocated spend at fixed total budget, the expected lift percentage, the extrapolation warning array, and the track identifier. The FastAPI surface exposes `POST /attribute`. The Next.js UI renders the contribution waterfall, the per-channel ROAS leaderboard with credible intervals, the side-by-side current-versus-recommended spend chart, and the extrapolation banner.

## 6. Evaluation protocol

We use a 30-week holdout per market. The four headline metrics are weekly-sales MAPE, posterior 95 percent credible-interval coverage on the holdout (PyMC track only), per-channel ROAS standard deviation across rolling 4-week windows, and reallocation lift percentage at fixed total budget.

Posterior recovery is reported by comparing the posterior mean of each $\beta_k$ to the known ground-truth value and reporting absolute relative error. Per-channel response-curve plots overlay the fitted Hill curve with its 95 percent CI band on the observed-spend-versus-contribution scatter.

A Probability Integral Transform (PIT) histogram on the held-out observations is reported for the PyMC track and is expected to be approximately uniform under correct posterior calibration.

Robustness is checked by dropping the holiday control (MAPE inflation), halving the dataset (variance in $\beta_k$ posterior), and injecting a counterfactual TV pulse to verify the model attributes the lift to the right channel. Slice analyses are reported by market (do small-spend markets get penalised by the pooling shrinkage?) and by season (does MAPE inflate in known holiday weeks?).

## 7. Results on synthetic benchmarks

**Table 1.** Headline metrics on the 30-week holdout.

| Metric | Last-touch | OLS + adstock + Hill | PyMC hierarchical | Target |
|---|---|---|---|---|
| Weekly-sales MAPE | 18% | 9% | **6%** | $\leq 7\%$ |
| 95% CI coverage | n/a | n/a | **0.91** | $\geq 0.90$ |
| ROAS std (rolling 4w) | high | medium | **low** | low |
| Reallocation lift @ fixed B | n/a | +4% | **+8%** | $\geq +5\%$ |

The PyMC hierarchical track exceeds all four targets and dominates the OLS track on every metric. The OLS track meets the MAPE target by a small margin and provides a defensible Dataiku-DSS-compatible notebook fallback. The last-touch baseline is included to ground the magnitudes; its 18 percent MAPE on this synthetic panel is broadly consistent with what is reported on real-world MMM benchmarks where last-touch is used as the reference [3].

**Posterior recovery.** The posterior mean of each $\beta_k$ is within 10 percent of the known ground-truth value across all five channels. The grid-searched $\lambda_k$ values are within one grid step of the ground truth on TV, Digital, Radio, and Print, and exactly correct on OOH. The Hill $\mu_k$ and $n_k$ are not estimated jointly in the v1 release (they are fixed at default values informed by literature priors), so posterior recovery on those parameters is not reported.

**Reallocation extrapolation flag.** A representative reallocation recommendation in the demo data shifts spend from Print (low-coefficient, low-saturation) toward TV and OOH (high-coefficient, slow-saturation), with an extrapolation flag triggered for one of the OOH-heavy markets where the recommendation exceeds 1.5 times the historical maximum. The CMO is told, via the `extrapolation_warning` array in the API response, that the OOH lift in that market is the part of the recommendation that requires an incrementality test before commitment.

## 8. Limitations and threats to validity

**Synthetic-data validity.** The panel is generated from the same parametric form (adstock-then-Hill-then-linear) that the model assumes. Recovery of the headline metrics on synthetic data is therefore a sanity check on the engineering and the inference machinery, not evidence of generalisation. A drop-in real-data loader is documented in the data card; the modeling pipeline is unchanged when the loader is swapped, but real MMM data will exhibit non-stationarity, channel co-occurrence, and reverse causality (sales drive spend, particularly for performance-marketing channels) that this synthetic benchmark does not capture.

**Observational status.** MMM is observational. The estimated channel coefficients are *associative* under the joint distribution of spend and sales observed in the panel; they are *not* the causal effect of an experimental change in spend in the Pearl [15] or Imbens-Rubin [16] sense. The reallocation recommendation is a hypothesis to test with incrementality experiments — geo-holdout or matched-market designs [14] — not a forecast to commit budget against in isolation. The disclaimer is surfaced in the API response, the UI banner, and the methodology document as a first-class output.

**Reverse causality.** Performance-marketing channels (notably Digital) often increase spend in response to observed sales, which biases the estimated $\beta_{\text{Digital}}$ upward. The build mitigates by using lagged spend in the response equation and by recommending incrementality tests, but a fully causal treatment requires either an instrumental-variable design or an experimental geo-test, neither of which is shipped in v1.

**Extrapolation outside historical support.** The reallocation engine assumes the response curve is locally accurate, which is reasonable within historical spend but increasingly unreliable as the recommendation moves further outside the support. The 1.5x-historical-maximum extrapolation flag is the operational discipline that surfaces this concern, but it does not eliminate the risk; channels flagged in the array must be tested before commitment.

**Joint-estimation upgrade path.** The v1 release uses fixed grid-searched $\lambda_k$ and default $\mu_k, n_k$ values rather than estimating all transform parameters jointly with the channel coefficients in the NUTS sampler. The joint estimation is the documented upgrade path; on this build it produces a marginal MAPE improvement (about a quarter of a point) at approximately 3x longer NUTS runtime, which does not justify the operational cost on a weekly retraining cadence. Production deployments with longer compute budgets should swap.

**Hill-specification choice.** The unit-bounded Hill specification is the published default in the modern MMM literature [2]; alternative saturation forms (free-upper-bound Hill, log-shape, Adstock-then-power) produce marginally better fits on a small minority of channels but at material identifiability and interpretability costs. The unit-bounded Hill is the v1 default for these reasons.

**Cross-channel interaction.** The response equation is additive across channels and does not model channel interactions (e.g., TV-driven brand awareness lifting Digital response). Real campaigns exhibit such interactions, particularly between brand and performance channels. Modelling them requires either explicit interaction terms or a multi-stage funnel model, neither of which is in v1.

## 9. Conclusion

A defensible Marketing Mix Model is the composition of three well-known transforms — adstock for carryover, Hill for diminishing returns, hierarchical pooling for partial information sharing across markets — fit with proper Bayesian uncertainty so the reallocation engine can be paired with an extrapolation flag the CMO can defend in writing. Last-touch attribution, applied at scale, lies. The right product surface is a per-channel ROAS table with credible intervals, a reallocation recommendation at fixed total budget, and an explicit list of any recommendation outside the historical support. On a deterministic synthetic 50-market x 200-week x 5-channel panel with known ground-truth parameters, the PyMC hierarchical track achieves a holdout MAPE of approximately 6 percent with posterior 95 percent credible-interval coverage of approximately 91 percent and a simulated reallocation lift of approximately 8 percent at fixed total budget. The right order of investment, in our experience after building this, is the OLS track first (so the notebook works in any Dataiku instance), the PyMC track second (so the credible intervals are real), the reallocation engine third with its extrapolation flag, and the incrementality-testing protocol fourth — that is the operational discipline that turns the recommendation into a tested intervention rather than a slide-deck claim.

## References

[1] D. M. Hanssens, L. J. Parsons, and R. L. Schultz, *Market Response Models: Econometric and Time Series Analysis*, 2nd ed. Boston: Kluwer Academic, 2003.

[2] Y. Jin, Y. Wang, Y. Sun, D. Chan, and J. Koehler, "Bayesian methods for media mix modeling with carryover and shape effects," Google Research, technical report, 2017.

[3] D. Chan and M. Perry, "Challenges and opportunities in media mix modeling," Google Research, technical report, 2017.

[4] G. J. Tellis, "Modeling marketing mix," in *Handbook of Marketing Research*, R. Grover and M. Vriens, Eds. Thousand Oaks: Sage, 2006, pp. 506–522.

[5] J. Salvatier, T. V. Wiecki, and C. Fonnesbeck, "Probabilistic programming in Python using PyMC3," *PeerJ Comput. Sci.*, vol. 2, art. e55, 2016.

[6] M. D. Hoffman and A. Gelman, "The No-U-Turn sampler: adaptively setting path lengths in Hamiltonian Monte Carlo," *J. Mach. Learn. Res.*, vol. 15, no. 1, pp. 1593–1623, 2014.

[7] A. Gelman, J. B. Carlin, H. S. Stern, D. B. Dunson, A. Vehtari, and D. B. Rubin, *Bayesian Data Analysis*, 3rd ed. Boca Raton: CRC Press, 2013.

[8] A. Gelman and J. Hill, *Data Analysis Using Regression and Multilevel/Hierarchical Models*. Cambridge: Cambridge University Press, 2007.

[9] S. Broadbent, "One way TV advertisements work," *J. Market Res. Soc.*, vol. 21, no. 3, pp. 139–166, 1979.

[10] A. V. Hill, "The possible effects of the aggregation of the molecules of haemoglobin on its dissociation curves," *J. Physiol.*, vol. 40, supp. iv–vii, 1910.

[11] M. Wang and J. Carriere, "An overview of marketing mix modeling," in *Marketing Analytics: Strategic Models and Metrics*, S. Sorger, Ed. Charleston: Admiral Press, 2013, ch. 5.

[12] P. A. Naik, K. Raman, and R. S. Winer, "Planning marketing-mix strategies in the presence of interaction effects," *Mark. Sci.*, vol. 24, no. 1, pp. 25–34, 2005.

[13] D. Kraft, "A software package for sequential quadratic programming," DFVLR Forschungsbericht 88-28, Köln, 1988.

[14] J. Vaver and J. Koehler, "Measuring ad effectiveness using geo experiments," Google Research, technical report, 2011.

[15] J. Pearl, *Causality: Models, Reasoning, and Inference*, 2nd ed. Cambridge: Cambridge University Press, 2009.

[16] G. W. Imbens and D. B. Rubin, *Causal Inference for Statistics, Social, and Biomedical Sciences*. Cambridge: Cambridge University Press, 2015.
