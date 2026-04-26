"""Two-track MMM: OLS fallback (Dataiku-friendly) + optional PyMC hierarchical."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import CHANNELS, SPEND_COLS
from .features import (
    DEFAULT_LAMBDAS, DEFAULT_MUS, DEFAULT_NS, adstock, hill, transform_panel,
)

MODEL_DIR = Path(__file__).resolve().parents[2] / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class MMMResult:
    """Lightweight container for a fitted MMM model — track-agnostic."""
    track: str  # "ols" or "pymc"
    betas: dict[str, float]
    lambdas: dict[str, float]
    mus: dict[str, float]
    ns: dict[str, float]
    market_alphas: dict[int, float]
    holiday_coef: float
    competitor_coef: float
    intercept: float
    beta_ci: dict[str, tuple[float, float]] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return dict(
            track=self.track,
            betas=self.betas, lambdas=self.lambdas, mus=self.mus, ns=self.ns,
            market_alphas=self.market_alphas,
            holiday_coef=self.holiday_coef, competitor_coef=self.competitor_coef,
            intercept=self.intercept, beta_ci=self.beta_ci,
        )


# ---------------------------------------------------------------------------
# Track A — OLS + adstock + Hill + market dummies + bootstrap CI
# ---------------------------------------------------------------------------

def _grid_search_lambdas(df: pd.DataFrame, candidate_lambdas: dict[str, list[float]] | None = None) -> dict[str, float]:
    """Coarse grid-search of adstock half-life per channel.

    Picks the lambda that maximises the absolute correlation between the
    adstocked-then-Hilled feature and `sales`, after de-meaning by market.
    """
    candidate_lambdas = candidate_lambdas or {
        "tv":      [0.50, 0.65, 0.75, 0.84, 0.90],
        "digital": [0.30, 0.45, 0.55, 0.65, 0.75],
        "radio":   [0.50, 0.65, 0.75, 0.82, 0.88],
        "print":   [0.50, 0.65, 0.72, 0.80, 0.85],
        "ooh":     [0.55, 0.68, 0.78, 0.84, 0.90],
    }
    df_sorted = df.sort_values(["market_id", "week"]).copy()
    sales_dm = df_sorted["sales"] - df_sorted.groupby("market_id")["sales"].transform("mean")
    best = {}
    for ch, candidates in candidate_lambdas.items():
        best_abs_corr, best_lam = -1.0, candidates[0]
        for lam in candidates:
            arr = np.empty(len(df_sorted))
            for m, g in df_sorted.groupby("market_id", sort=False):
                idx = g.index
                tilde = adstock(g[f"channel_spend_{ch}"].to_numpy(), lam)
                feat = hill(tilde, DEFAULT_MUS[ch], DEFAULT_NS[ch])
                feat_dm = feat - feat.mean()
                arr[df_sorted.index.get_indexer(idx)] = feat_dm
            r = float(np.corrcoef(arr, sales_dm)[0, 1])
            if abs(r) > best_abs_corr:
                best_abs_corr, best_lam = abs(r), lam
        best[ch] = best_lam
    return best


def fit_ols_mmm(df: pd.DataFrame, holdout_weeks: int = 30, n_bootstrap: int = 200, seed: int = 42) -> MMMResult:
    """Fit the OLS MMM on the training portion and bootstrap a CI on betas."""
    import statsmodels.api as sm

    train_mask = df["week"] < (df["week"].max() - holdout_weeks + 1)
    df_train = df.loc[train_mask].copy()

    lambdas = _grid_search_lambdas(df_train)
    mus = dict(DEFAULT_MUS)
    ns = dict(DEFAULT_NS)

    df_train_t = transform_panel(df_train, lambdas, mus, ns)
    feat_cols = [f"feat_{ch}" for ch in CHANNELS]
    extra_cols = ["holidays_count", "competitor_index"]

    market_dummies = pd.get_dummies(df_train_t["market_id"], prefix="m", drop_first=True)
    X = pd.concat([df_train_t[feat_cols + extra_cols], market_dummies], axis=1).astype(float)
    X = sm.add_constant(X)
    y = df_train_t["sales"].astype(float)

    model = sm.OLS(y, X).fit()

    # Bootstrap CI on betas via residual resampling.
    rng = np.random.default_rng(seed)
    resid = (y - model.fittedvalues).to_numpy()
    bootstrap_betas = {ch: [] for ch in CHANNELS}
    for _ in range(n_bootstrap):
        y_boot = model.fittedvalues + rng.choice(resid, size=len(resid), replace=True)
        m_boot = sm.OLS(y_boot, X).fit()
        for ch in CHANNELS:
            bootstrap_betas[ch].append(float(m_boot.params.get(f"feat_{ch}", np.nan)))

    beta_ci = {
        ch: (
            float(np.nanpercentile(arr, 2.5)),
            float(np.nanpercentile(arr, 97.5)),
        )
        for ch, arr in bootstrap_betas.items()
    }
    betas = {ch: float(model.params.get(f"feat_{ch}", 0.0)) for ch in CHANNELS}

    market_alphas = {}
    intercept = float(model.params["const"])
    for m in df_train_t["market_id"].unique():
        if m == df_train_t["market_id"].min():
            market_alphas[int(m)] = 0.0
        else:
            market_alphas[int(m)] = float(model.params.get(f"m_{m}", 0.0))

    return MMMResult(
        track="ols",
        betas=betas, lambdas=lambdas, mus=mus, ns=ns,
        market_alphas=market_alphas,
        holiday_coef=float(model.params.get("holidays_count", 0.0)),
        competitor_coef=float(model.params.get("competitor_index", 0.0)),
        intercept=intercept,
        beta_ci=beta_ci,
    )


# ---------------------------------------------------------------------------
# Track B — PyMC hierarchical (optional dependency)
# ---------------------------------------------------------------------------

def fit_pymc_mmm(df: pd.DataFrame, holdout_weeks: int = 30, draws: int = 1500, tune: int = 1500):
    """Fit a hierarchical PyMC MMM. Returns (MMMResult, idata).

    Requires the optional `[bayes]` extras: `pip install -e ".[bayes]"`.
    """
    import pymc as pm

    train_mask = df["week"] < (df["week"].max() - holdout_weeks + 1)
    df_t = df.loc[train_mask].sort_values(["market_id", "week"]).copy()
    market_idx = df_t["market_id"].astype(int).to_numpy()
    n_markets = int(market_idx.max()) + 1

    # Pre-compute spend tensors per channel.
    spend_arr = {
        ch: df_t[f"channel_spend_{ch}"].to_numpy().astype(float) for ch in CHANNELS
    }
    holidays = df_t["holidays_count"].to_numpy().astype(float)
    competitor = df_t["competitor_index"].to_numpy().astype(float)
    y = df_t["sales"].to_numpy().astype(float)

    # We use *fixed* per-channel adstock + Hill (grid-searched) and let PyMC
    # learn betas + market alphas + sigma. Full joint estimation of lambda/mu/n
    # is feasible but takes a multi-minute NUTS run on CPU; this version
    # finishes in ~2 min.
    lambdas = _grid_search_lambdas(df_t)
    feat_arrays = {}
    for ch in CHANNELS:
        feat = np.empty_like(spend_arr[ch])
        for m in range(n_markets):
            mask = market_idx == m
            tilde = adstock(spend_arr[ch][mask], lambdas[ch])
            feat[mask] = hill(tilde, DEFAULT_MUS[ch], DEFAULT_NS[ch])
        feat_arrays[ch] = feat

    with pm.Model() as model:
        mu_alpha = pm.Normal("mu_alpha", mu=0.0, sigma=5.0)
        sigma_alpha = pm.HalfNormal("sigma_alpha", sigma=2.0)
        alpha = pm.Normal("alpha", mu=mu_alpha, sigma=sigma_alpha, shape=n_markets)
        beta = pm.HalfNormal("beta", sigma=2.0, shape=len(CHANNELS))
        gamma_h = pm.Normal("gamma_h", mu=0.0, sigma=2.0)
        gamma_c = pm.Normal("gamma_c", mu=0.0, sigma=2.0)
        sigma = pm.HalfNormal("sigma", sigma=2.0)

        contrib = sum(beta[i] * feat_arrays[ch] for i, ch in enumerate(CHANNELS))
        mu = alpha[market_idx] + contrib + gamma_h * holidays + gamma_c * competitor
        pm.Normal("y_obs", mu=mu, sigma=sigma, observed=y)

        idata = pm.sample(draws=draws, tune=tune, chains=4, cores=1, target_accept=0.9, random_seed=42)

    posterior = idata.posterior
    betas = {ch: float(posterior["beta"].mean(("chain", "draw")).values[i]) for i, ch in enumerate(CHANNELS)}
    beta_ci = {
        ch: (
            float(posterior["beta"].quantile(0.025, ("chain", "draw")).values[i]),
            float(posterior["beta"].quantile(0.975, ("chain", "draw")).values[i]),
        )
        for i, ch in enumerate(CHANNELS)
    }
    alphas = {int(m): float(posterior["alpha"].mean(("chain", "draw")).values[m]) for m in range(n_markets)}

    return MMMResult(
        track="pymc",
        betas=betas, lambdas=lambdas, mus=dict(DEFAULT_MUS), ns=dict(DEFAULT_NS),
        market_alphas=alphas,
        holiday_coef=float(posterior["gamma_h"].mean(("chain", "draw")).values),
        competitor_coef=float(posterior["gamma_c"].mean(("chain", "draw")).values),
        intercept=float(posterior["mu_alpha"].mean(("chain", "draw")).values),
        beta_ci=beta_ci,
    ), idata


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save(result: MMMResult, name: str = "mmm.pkl") -> Path:
    path = MODEL_DIR / name
    joblib.dump(result, path)
    # Also write a JSON sidecar for inspection.
    with open(path.with_suffix(".json"), "w") as f:
        json.dump(result.to_dict(), f, indent=2)
    return path


def load(name: str = "mmm.pkl") -> MMMResult:
    return joblib.load(MODEL_DIR / name)
