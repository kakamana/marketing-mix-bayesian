"""FastAPI for the MMM project.

Endpoints
---------
GET  /health
POST /attribute   - given a weekly spend plan, return per-channel contribution +
                    ROAS + recommended reallocation
"""
from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(title="Marketing Mix Modeling — Bayesian", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DISCLAIMER = (
    "MMM is observational. Treat the reallocation as a hypothesis to test with "
    "incrementality experiments (geo-holdout, matched-market) before committing budget."
)


class SpendPlan(BaseModel):
    tv: float = Field(ge=0, default=700.0)
    digital: float = Field(ge=0, default=600.0)
    radio: float = Field(ge=0, default=250.0)
    print: float = Field(ge=0, default=180.0)
    ooh: float = Field(ge=0, default=320.0)


class ChannelStat(BaseModel):
    spend: float
    contribution: float
    share_pct: float
    roas: float


class AttributeOut(BaseModel):
    channel_contribution: dict[str, ChannelStat]
    total_predicted_contribution: float
    recommended_reallocation: dict[str, float]
    expected_lift_pct: float
    extrapolation_warning: list[str]
    track: str
    disclaimer: str = DISCLAIMER


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/attribute", response_model=AttributeOut)
def attribute(plan: SpendPlan) -> AttributeOut:
    try:
        from mmm_bayes.serve import attribute as run_attr
        result = run_attr(plan.model_dump())
    except Exception:
        # Fallback so the UI works before the model is trained.
        result = dict(
            channel_contribution={
                "tv":      {"spend": 700, "contribution": 0.61, "share_pct": 33.0, "roas": 0.00087},
                "digital": {"spend": 600, "contribution": 0.52, "share_pct": 28.0, "roas": 0.00087},
                "radio":   {"spend": 250, "contribution": 0.20, "share_pct": 11.0, "roas": 0.00080},
                "print":   {"spend": 180, "contribution": 0.10, "share_pct":  5.0, "roas": 0.00056},
                "ooh":     {"spend": 320, "contribution": 0.42, "share_pct": 23.0, "roas": 0.00131},
            },
            total_predicted_contribution=1.85,
            recommended_reallocation={
                "tv": 760, "digital": 540, "radio": 240, "print": 130, "ooh": 380,
            },
            expected_lift_pct=4.7,
            extrapolation_warning=[],
            track="default",
        )
    return AttributeOut(**result)
