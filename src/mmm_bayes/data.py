"""Synthetic MMM panel generator — 50 markets × 200 weeks × 5 channels.

Run as:
    python -m mmm_bayes.data
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import CHANNELS, SPEND_COLS

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
PROCESSED = DATA_DIR / "processed"

# Ground-truth parameters used to generate the panel; the modeling code does NOT see these.
TRUE_BETAS = {"tv": 1.30, "digital": 0.95, "radio": 0.55, "print": 0.30, "ooh": 0.50}
TRUE_LAMBDAS = {"tv": 0.84, "digital": 0.50, "radio": 0.76, "print": 0.71, "ooh": 0.79}
TRUE_HILL_MU = {"tv": 600.0, "digital": 350.0, "radio": 200.0, "print": 150.0, "ooh": 250.0}
TRUE_HILL_N = {"tv": 0.8, "digital": 1.4, "radio": 1.0, "print": 1.1, "ooh": 0.9}


def _adstock(x: np.ndarray, lam: float) -> np.ndarray:
    out = np.empty_like(x, dtype=float)
    out[0] = x[0]
    for t in range(1, len(x)):
        out[t] = x[t] + lam * out[t - 1]
    return out


def _hill(x: np.ndarray, mu: float, n: float) -> np.ndarray:
    return np.power(x, n) / (np.power(mu, n) + np.power(x, n) + 1e-9)


def _spend_for_market(rng: np.random.Generator, n_weeks: int, channel: str) -> np.ndarray:
    """A per-market, per-channel weekly spend series — base + seasonality + pulses."""
    base = {"tv": 700, "digital": 600, "radio": 250, "print": 180, "ooh": 320}[channel]
    season_amp = {"tv": 0.30, "digital": 0.20, "radio": 0.15, "print": 0.10, "ooh": 0.20}[channel]
    week = np.arange(n_weeks)
    season = 1 + season_amp * np.sin(2 * np.pi * week / 52.0)
    noise = rng.normal(1.0, 0.10, n_weeks).clip(0.6, 1.4)

    pulses = np.zeros(n_weeks)
    n_pulses = rng.integers(2, 8)
    pulse_weeks = rng.choice(n_weeks, size=n_pulses, replace=False)
    pulses[pulse_weeks] = rng.uniform(0.4, 1.5, size=n_pulses) * base
    series = base * season * noise + pulses
    return series.clip(min=0)


def generate_mmm_panel(n_markets: int = 50, n_weeks: int = 200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for m in range(n_markets):
        market_alpha = float(rng.normal(40.0, 6.0))
        spends = {ch: _spend_for_market(rng, n_weeks, ch) for ch in CHANNELS}
        adstocked = {ch: _adstock(spends[ch], TRUE_LAMBDAS[ch]) for ch in CHANNELS}
        hilled = {
            ch: _hill(adstocked[ch], TRUE_HILL_MU[ch], TRUE_HILL_N[ch])
            for ch in CHANNELS
        }
        contribs = sum(TRUE_BETAS[ch] * hilled[ch] for ch in CHANNELS)
        holidays = rng.poisson(0.2, n_weeks).astype(int)
        competitor = np.clip(0.4 + 0.2 * np.sin(2 * np.pi * np.arange(n_weeks) / 13.0)
                              + rng.normal(0, 0.05, n_weeks), 0, 1)
        sales = (
            market_alpha
            + 100.0 * contribs
            + 5.0 * holidays
            - 8.0 * competitor
            + rng.normal(0, 1.5, n_weeks)
        )
        for t in range(n_weeks):
            rows.append({
                "market_id": m,
                "week": t,
                "channel_spend_tv": spends["tv"][t],
                "channel_spend_digital": spends["digital"][t],
                "channel_spend_radio": spends["radio"][t],
                "channel_spend_print": spends["print"][t],
                "channel_spend_ooh": spends["ooh"][t],
                "holidays_count": holidays[t],
                "competitor_index": competitor[t],
                "sales": sales[t],
            })
    return pd.DataFrame(rows)


def make_training_frame(n_markets: int = 50, n_weeks: int = 200, seed: int = 42) -> pd.DataFrame:
    df = generate_mmm_panel(n_markets=n_markets, n_weeks=n_weeks, seed=seed)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    out = PROCESSED / "mmm_panel.parquet"
    df.to_parquet(out, index=False)
    return df


if __name__ == "__main__":
    df = make_training_frame()
    print(f"wrote {len(df):,} rows -> data/processed/mmm_panel.parquet")
    print(f"sales mean: {df['sales'].mean():.1f}  std: {df['sales'].std():.1f}")
    print(df.head())
