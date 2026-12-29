from fastapi.testclient import TestClient

from ml_drift_monitor.api import app

client = TestClient(app)


def test_health() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "version": "0.3.0"}


def test_drift_report_endpoint() -> None:
    rows = [{"amount": float(value), "segment": "retail"} for value in range(100)]
    response = client.post(
        "/drift/report",
        json={
            "reference": rows,
            "current": rows,
            "numeric_features": ["amount"],
            "categorical_features": ["segment"],
        },
    )
    assert response.status_code == 200
    report = response.json()
    assert report["summary"]["overall_status"] == "stable"
    assert report["features"]["amount"]["psi"] == 0.0


def test_drift_report_returns_bad_request_for_unknown_feature() -> None:
    response = client.post(
        "/drift/report",
        json={
            "reference": [{"amount": 1.0}],
            "current": [{"amount": 2.0}],
            "numeric_features": ["unknown"],
        },
    )
    assert response.status_code == 400
    assert "Features missing" in response.json()["detail"]


def test_invalid_thresholds_return_validation_error() -> None:
    response = client.post(
        "/drift/report",
        json={
            "reference": [{"amount": 1.0}],
            "current": [{"amount": 2.0}],
            "numeric_features": ["amount"],
            "warning": 0.5,
            "alert": 0.25,
        },
    )
    assert response.status_code == 422
