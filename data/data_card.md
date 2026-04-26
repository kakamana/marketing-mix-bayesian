# Data Card — Marketing Mix Modeling

## Dataset composition

| Layer | Source | Rows × cols | Purpose |
|-------|--------|-------------|---------|
| Synthetic weekly panel | `src/mmm_bayes/data.py` | 50 markets × 200 weeks = 10,000 rows × 11 cols (50,000 spend-channel observations when melted) | Reproducible MMM benchmark |

## Fields

| Field | Type | Notes |
|-------|------|-------|
| `market_id` | int | 0..49 |
| `week` | int | 0..199 |
| `channel_spend_tv` | float | weekly TV spend |
| `channel_spend_digital` | float | weekly Digital spend |
| `channel_spend_radio` | float | weekly Radio spend |
| `channel_spend_print` | float | weekly Print spend |
| `channel_spend_ooh` | float | weekly OOH spend |
| `holidays_count` | int | major holidays in that week × market |
| `competitor_index` | float | 0..1 normalized competitor intensity |
| `sales` | float | weekly sales (response variable) |

## Generation logic
For each market $m$ and channel $k$:
- Spend follows a per-market base + sinusoidal seasonality + random pulses (campaigns).
- Adstocked + Hill-saturated and combined with market intercept + holiday + competitor effects + Gaussian noise to produce `sales`.
- Adstock half-lives: TV=4w, Digital=1w, Radio=2.5w, Print=2w, OOH=3w.
- Hill EC50 (per channel), Hill slope $n=0.8$ for TV, $n=1.4$ for Digital.

## Known biases
- Synthetic — does not reflect any real advertiser.
- Multicollinearity is intentionally moderate (channels co-move during big campaigns) so the MMM has to do real work.

## Splits
- Train: weeks 0–169 (all markets).
- Holdout: weeks 170–199 (all markets) = 1,500 rows.

## Reproducing
```bash
python -m mmm_bayes.data
```
Writes `data/processed/mmm_panel.parquet`. Seed = 42.

## Licensing
MIT.
