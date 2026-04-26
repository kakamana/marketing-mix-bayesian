"""Inference + budget-reallocation engine."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from . import CHANNELS
from .features import adstock, hill
from .models import MMMResult, load

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


@lru_cache(maxsize=1)
def _load_model() -> MMMResult:
    return load("mmm.pkl")


@lru_cache(maxsize=1)
def _load_panel() -> pd.DataFrame:
    return pd.read_parquet(DATA_DIR / "processed" / "mmm_panel.parquet")


def attribute(spend_plan: dict[str, float]) -> dict:
    """Compute per-channel contribution + ROAS for a single weekly spend plan
    (averaged across markets), then propose a reallocation that holds total
    spend constant.

    spend_plan keys must be the channel names in `CHANNELS`.
    """
    try:
        result = _load_model()
    except Exception:
        # Fallback to defaults so the API can answer before training.
        from .features import DEFAULT_LAMBDAS, DEFAULT_MUS, DEFAULT_NS
        result = MMMResult(
            track="default",
            betas={"tv": 1.30, "digital": 0.95, "radio": 0.55, "print": 0.30, "ooh": 0.50},
            lambdas=DEFAULT_LAMBDAS, mus=DEFAULT_MUS, ns=DEFAULT_NS,
            market_alphas={}, holiday_coef=0.0, competitor_coef=0.0, intercept=0.0,
        )

    # Make sure every channel has a value (default to historical mean if missing).
    panel = _load_panel()
    plan = {ch: float(spend_plan.get(ch, panel[f"channel_spend_{ch}"].mean())) for ch in CHANNELS}

    # Steady-state adstock approximation: tilde_x = x / (1 - lambda).
    # OK for a forward-looking weekly plan.
    contrib = {}
    for ch in CHANNELS:
        tilde = plan[ch] / max(1.0 - result.lambdas[ch], 1e-3)
        h = float(hill(np.array([tilde]), result.mus[ch], result.ns[ch])[0])
        contrib[ch] = float(result.betas[ch] * h)
    total_contrib = sum(contrib.values())
    total_spend = sum(plan.values())
    channel_contribution = {
        ch: dict(
            spend=round(plan[ch], 2),
            contribution=round(contrib[ch], 4),
            share_pct=round(100.0 * contrib[ch] / max(total_contrib, 1e-9), 2),
            roas=round(contrib[ch] / max(plan[ch], 1e-6), 5),
        )
        for ch in CHANNELS
    }
    realloc, lift_pct, extrapolation = recommend_reallocation(plan, result)

    return dict(
        channel_contribution=channel_contribution,
        total_predicted_contribution=round(total_contrib, 4),
        recommended_reallocation={ch: round(v, 2) for ch, v in realloc.items()},
        expected_lift_pct=round(lift_pct, 3),
        extrapolation_warning=extrapolation,
        track=result.track,
    )


def recommend_reallocation(
    current_plan: dict[str, float],
    result: MMMResult,
) -> tuple[dict[str, float], float, list[str]]:
    """Find the spend allocation that maximises sum_k beta_k * Hill_k(adstocked) at fixed total."""
    panel = _load_panel()
    hist_max = {ch: float(panel[f"channel_spend_{ch}"].max()) for ch in CHANNELS}

    total = sum(current_plan.values())
    keys = CHANNELS
    x0 = np.array([current_plan[ch] for ch in keys])

    def neg_response(x):
        s = 0.0
        for i, ch in enumerate(keys):
            tilde = x[i] / max(1.0 - result.lambdas[ch], 1e-3)
            s += result.betas[ch] * hill(np.array([tilde]), result.mus[ch], result.ns[ch])[0]
        return -s

    constraints = ({"type": "eq", "fun": lambda x: x.sum() - total},)
    bounds = [(0.0, None) for _ in keys]
    res = minimize(neg_response, x0, method="SLSQP", bounds=bounds, constraints=constraints)
    new_alloc = {ch: max(float(v), 0.0) for ch, v in zip(keys, res.x)}

    # Lift in % vs current allocation.
    base = -neg_response(x0)
    new = -neg_response(np.array([new_alloc[ch] for ch in keys]))
    lift_pct = 100.0 * (new - base) / max(abs(base), 1e-9)

    extrapolation = [ch for ch in keys if new_alloc[ch] > 1.5 * hist_max[ch]]
    return new_alloc, lift_pct, extrapolation
