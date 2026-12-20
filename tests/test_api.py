from fastapi.testclient import TestClient

import src.api.main as main
from src.api.security import create_token
from src.models.explain import predict_and_explain

# No "with" block, so startup (DB init) is not triggered
client = TestClient(main.app)


def auth():
    return {"Authorization": f"Bearer {create_token('tester')}"}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_predict_requires_token(risky):
    assert client.post("/predict", json=risky).status_code == 401


def test_predict_rejects_garbage_token(risky):
    r = client.post("/predict", json=risky,
                    headers={"Authorization": "Bearer garbage"})
    assert r.status_code == 401


def test_predict_validation_error(risky):
    risky["age"] = 5
    assert client.post("/predict", json=risky, headers=auth()).status_code == 422


def test_predict_ok(monkeypatch, risky):
    # Replace the DB-writing helper so the test needs no database
    monkeypatch.setattr(
        main, "_score_and_store",
        lambda customer, user: predict_and_explain(customer.model_dump()))
    r = client.post("/predict", json=risky, headers=auth())
    assert r.status_code == 200
    assert r.json()["decision"] == "REJECTED"