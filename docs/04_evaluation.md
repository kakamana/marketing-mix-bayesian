# Evaluation Plan — Marketing Mix Modeling

## 1. Held-out test set
Last 30 weeks of every market (= 1500 holdout rows).

## 2. Primary scorecard

| Model | MAPE | 95% CI coverage | ROAS std | Reallocation lift |
|-------|------|-----------------|----------|--------------------|
| Last-touch | – | – | – | – |
| OLS + adstock + Hill | – | – | – | – |
| PyMC hierarchical | – | – | – | – |

## 3. Calibration of uncertainty
PyMC track only: report PIT histogram on the held-out set; ideally uniform.

## 4. Per-channel response curves
Plot fitted Hill curve per channel with 95% CI band overlaid on observed spend × contribution scatter.

## 5. Reallocation simulation
Take last 4 weeks per market, freeze total spend $B$, run the optimizer, report:
- per-channel Δ% spend
- expected sales lift in $
- "extrapolation flag" if any new spend > 1.5× historical max for that channel

## 6. Robustness
- Drop the holiday control → measure MAPE inflation.
- Halve the dataset → measure variance in $\beta_k$ posterior.
- Inject a counterfactual TV pulse → verify the model attributes the lift.

## 7. Slice analysis
- By market — do small-spend markets get penalized by the pooling shrinkage?
- By season — does MAPE inflate in known holiday weeks?

## 8. Deployment readiness checklist
- [ ] MAPE ≤ 7% on holdout
- [ ] PyMC posterior has $\hat{R} \le 1.01$ for all parameters
- [ ] Reallocation lift ≥ 5% simulated
- [ ] `/attribute` returns extrapolation flag when applicable
- [ ] Disclaimer surfaced in UI: associative, recommend incrementality tests
