from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_attribute_stub():
    payload = {"tv": 700, "digital": 600, "radio": 250, "print": 180, "ooh": 320}
    r = client.post("/attribute", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert "channel_contribution" in body
    assert "recommended_reallocation" in body
    assert set(body["recommended_reallocation"].keys()) >= {"tv", "digital", "radio", "print", "ooh"}
    # Reallocation should preserve total spend.
    total_in = sum(payload.values())
    total_out = sum(body["recommended_reallocation"].values())
    assert abs(total_in - total_out) / total_in < 0.05


def test_data_generator_deterministic():
    from mmm_bayes.data import generate_mmm_panel
    a = generate_mmm_panel(n_markets=3, n_weeks=10, seed=42)
    b = generate_mmm_panel(n_markets=3, n_weeks=10, seed=42)
    assert (a == b).all().all()


def test_adstock_and_hill_shapes():
    import numpy as np
    from mmm_bayes.features import adstock, hill
    x = np.array([100.0, 0.0, 0.0, 0.0])
    a = adstock(x, lam=0.5)
    assert a[0] == 100.0
    assert a[1] == 50.0
    assert a[2] == 25.0
    h = hill(np.array([100.0, 200.0, 600.0]), mu=200.0, n=1.0)
    assert 0 < h[0] < h[1] < h[2] < 1.0
