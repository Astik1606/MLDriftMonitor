from pathlib import Path

from ml_drift_monitor.reporting import render_html_report, write_html_report


def sample_report(feature_name: str = "amount") -> dict:
    return {
        "summary": {
            "reference_rows": 100,
            "current_rows": 80,
            "overall_status": "alert",
            "warnings": 0,
            "alerts": 1,
        },
        "features": {
            feature_name: {
                "type": "numeric",
                "psi": 0.42,
                "status": "alert",
                "reference_missing_share": 0.0,
                "current_missing_share": 0.05,
            }
        },
    }


def test_html_report_contains_summary_and_feature() -> None:
    rendered = render_html_report(sample_report())
    assert "ML Drift Monitor" in rendered
    assert "amount" in rendered
    assert "0.4200" in rendered
    assert "ALERT" in rendered
    assert "5.00%" in rendered


def test_html_report_escapes_feature_names() -> None:
    rendered = render_html_report(sample_report("<script>alert('x')</script>"))
    assert "<script>alert('x')</script>" not in rendered
    assert "&lt;script&gt;" in rendered


def test_write_html_report(tmp_path: Path) -> None:
    output = tmp_path / "report.html"
    write_html_report(sample_report(), output)
    assert output.read_text(encoding="utf-8").startswith("<!doctype html>")
