# Data Sources — Marketing Mix Modeling

## Primary
| # | Source | Description | License |
|---|--------|-------------|---------|
| 1 | `src/mmm_bayes/data.py` | Synthetic 50 × 200 panel, seed=42 | MIT |

## Reference benchmarks (used to calibrate adstock / Hill shape, NOT joined into the dataset)
| Source | URL | Use |
|--------|-----|-----|
| Google MMM whitepaper | https://research.google/pubs/pub46001/ | Adstock + Hill priors |
| Meta Robyn open-source | https://github.com/facebookexperimental/Robyn | Hill-shape sanity ranges |
| Nielsen Media Mix Optimization | https://www.nielsen.com/insights/2019/the-state-of-marketing-mix-modeling/ | Realism check on contribution shares |

## Reproduce
```bash
python -m mmm_bayes.data
# -> data/processed/mmm_panel.parquet
```
