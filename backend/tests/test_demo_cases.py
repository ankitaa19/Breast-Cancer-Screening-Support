from app.demo_cases import run


def test_five_distinct_demo_cases_run_through_prediction_api():
    rows = run()
    ids = [r["case"]["sample_id"] for r in rows]
    assert len(rows) == 5 and len(set(ids)) == 5
    assert {r["sample"]["split"] for r in rows} == {"test"}          # real held-out samples, no synthetic data
    for r in rows:
        for p in r["predictions"].values():
            assert 0 <= p["malignant_probability"] <= 1
            assert p["flagged"] == (p["malignant_probability"] >= p["threshold"])
    labels = {r["case"]["label"]: r for r in rows}
    assert labels["A"]["predictions"]["logistic_regression"]["flagged"] is True
    assert labels["B"]["predictions"]["logistic_regression"]["flagged"] is False
    assert labels["D"]["sample"]["dataset_label"] == "malignant" and labels["D"]["predictions"]["logistic_regression"]["flagged"] is False
    assert labels["E"]["sample"]["dataset_label"] == "benign" and labels["E"]["predictions"]["logistic_regression"]["flagged"] is True
