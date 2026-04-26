"""Adstock + Hill saturation transforms used in both the OLS and the PyMC tracks."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import CHANNELS, SPEND_COLS


def adstock(x: np.ndarray, lam: float) -> np.ndarray:
    """Geometric adstock: tilde_x_t = x_t + lam * tilde_x_{t-1}."""
    out = np.empty_like(x, dtype=float)
    out[0] = x[0]
    for t in range(1, len(x)):
        out[t] = x[t] + lam * out[t - 1]
    return out


def hill(x: np.ndarray, mu: float, n: float) -> np.ndarray:
    """Hill saturation: x^n / (mu^n + x^n)."""
    x = np.asarray(x, dtype=float)
    return np.power(x, n) / (np.power(mu, n) + np.power(x, n) + 1e-9)


def transform_panel(
    df: pd.DataFrame,
    lambdas: dict[str, float],
    mus: dict[str, float],
    ns: dict[str, float],
) -> pd.DataFrame:
    """Apply per-channel adstock + Hill within each market.

    Returns a frame with `feat_<channel>` columns added.
    """
    out = df.sort_values(["market_id", "week"]).copy()
    feats = {ch: np.empty(len(out)) for ch in CHANNELS}
    for m, g in out.groupby("market_id", sort=False):
        idx = g.index.to_numpy()
        for ch in CHANNELS:
            x = g[f"channel_spend_{ch}"].to_numpy()
            tilde = adstock(x, lambdas[ch])
            feats[ch][out.index.get_indexer(idx)] = hill(tilde, mus[ch], ns[ch])
    for ch in CHANNELS:
        out[f"feat_{ch}"] = feats[ch]
    return out


# Sensible default Hill / adstock starting points — to be tuned via grid search.
DEFAULT_LAMBDAS = {"tv": 0.85, "digital": 0.50, "radio": 0.75, "print": 0.70, "ooh": 0.78}
DEFAULT_MUS = {"tv": 600.0, "digital": 350.0, "radio": 200.0, "print": 150.0, "ooh": 250.0}
DEFAULT_NS = {"tv": 1.0, "digital": 1.2, "radio": 1.0, "print": 1.0, "ooh": 1.0}
