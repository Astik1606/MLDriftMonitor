"""Dependency-free HTML rendering for drift reports."""

from html import escape
from pathlib import Path


def _status_badge(status: str) -> str:
    safe_status = escape(status)
    return f'<span class="badge {safe_status}">{safe_status.upper()}</span>'


def render_html_report(report: dict) -> str:
    """Render a self-contained HTML report without external assets."""
    summary = report["summary"]
    rows = []
    for feature, values in report["features"].items():
        psi = float(values["psi"])
        width = min(psi / 0.5 * 100, 100)
        rows.append(f"""
        <tr>
          <td><strong>{escape(feature)}</strong><small>{escape(values['type'])}</small></td>
          <td class="numeric">{psi:.4f}</td>
          <td>{_status_badge(values['status'])}</td>
          <td>
            <div class="bar" aria-label="PSI {psi:.4f}">
              <div class="bar-value {escape(values['status'])}" style="width:{width:.1f}%"></div>
            </div>
          </td>
          <td class="numeric">{values['reference_missing_share']:.2%}</td>
          <td class="numeric">{values['current_missing_share']:.2%}</td>
        </tr>""")

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>ML Drift Monitor</title>
  <style>
    :root {{ color-scheme: light; font-family: Inter, Arial, sans-serif; color: #172033; }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; background: #f4f6fa; }}
    main {{ max-width: 1180px; margin: 0 auto; padding: 40px 24px; }}
    header {{ display: flex; justify-content: space-between; gap: 24px; align-items: end; }}
    h1 {{ margin: 0 0 8px; font-size: 30px; }}
    p {{ color: #657087; }}
    .cards {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin: 28px 0; }}
    .card, .panel {{ background: white; border: 1px solid #e4e8f0; border-radius: 14px; }}
    .card {{ padding: 18px; }}
    .card small, td small {{ display: block; color: #78839a; margin-top: 5px; }}
    .card strong {{ display: block; margin-top: 7px; font-size: 24px; }}
    .panel {{ overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; min-width: 850px; }}
    th, td {{ padding: 16px; border-bottom: 1px solid #edf0f5; text-align: left; }}
    th {{ color: #657087; background: #fafbfc; font-size: 12px; text-transform: uppercase; }}
    tr:last-child td {{ border-bottom: 0; }}
    .numeric {{ text-align: right; font-variant-numeric: tabular-nums; }}
    .badge {{ display: inline-block; padding: 5px 9px; border-radius: 20px; font-size: 11px; }}
    .stable {{ background: #e4f6ed; color: #17764a; }}
    .warning {{ background: #fff2cc; color: #946200; }}
    .alert {{ background: #ffe5e5; color: #b4232d; }}
    .bar {{ height: 8px; min-width: 120px; background: #edf0f5; border-radius: 8px; overflow: hidden; }}
    .bar-value {{ height: 100%; }}
    footer {{ margin-top: 18px; font-size: 12px; color: #78839a; }}
    @media (max-width: 760px) {{ .cards {{ grid-template-columns: repeat(2, 1fr); }}
      header {{ align-items: start; flex-direction: column; }} main {{ padding: 24px 14px; }} }}
  </style>
</head>
<body><main>
  <header>
    <div><h1>ML Drift Monitor</h1><p>Reference and current input-data comparison</p></div>
    {_status_badge(summary['overall_status'])}
  </header>
  <section class="cards">
    <div class="card"><small>Reference rows</small><strong>{summary['reference_rows']}</strong></div>
    <div class="card"><small>Current rows</small><strong>{summary['current_rows']}</strong></div>
    <div class="card"><small>Warnings</small><strong>{summary['warnings']}</strong></div>
    <div class="card"><small>Alerts</small><strong>{summary['alerts']}</strong></div>
  </section>
  <section class="panel"><table>
    <thead><tr><th>Feature</th><th class="numeric">PSI</th><th>Status</th><th>Relative PSI</th>
      <th class="numeric">Missing, reference</th><th class="numeric">Missing, current</th></tr></thead>
    <tbody>{''.join(rows)}</tbody>
  </table></section>
  <footer>PSI bar is capped at 0.5 for readability. Missing values are included in drift calculations.</footer>
</main></body></html>"""


def write_html_report(report: dict, output: Path) -> None:
    """Write an HTML report to a UTF-8 file."""
    output.write_text(render_html_report(report), encoding="utf-8")
