from src.models.explain import predict_and_explain


def test_risky_is_rejected(risky):
    assert predict_and_explain(risky)["decision"] == "REJECTED"


def test_safe_is_approved(safe):
    assert predict_and_explain(safe)["decision"] == "APPROVED"


def test_output_structure(risky):
    res = predict_and_explain(risky, top_n=5)
    assert 0 <= res["default_probability"] <= 1
    assert len(res["top_reasons"]) == 5
    impacts = [abs(r["impact"]) for r in res["top_reasons"]]
    assert impacts == sorted(impacts, reverse=True)