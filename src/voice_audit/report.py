"""Static HTML audit report (no server, no JS, opens in any browser).

Sections: headline numbers, per-rule precision/recall, tone-model
calibration chart, example findings with evidence, review queue,
quarantined records. All evidence text is already redacted.
"""

import html
from pathlib import Path

from .rules import RULE_DESCRIPTIONS

CSS = """
body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;margin:0;background:#f6f7f9;color:#1d2330}
main{max-width:1100px;margin:0 auto;padding:32px 24px 64px}
h1{font-size:26px;margin:0 0 4px} h2{font-size:18px;margin:36px 0 12px}
.sub{color:#5b6475;margin:0 0 24px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px}
.card{background:#fff;border:1px solid #e3e6ec;border-radius:10px;padding:14px 16px}
.card .label{font-size:12px;color:#5b6475;text-transform:uppercase;letter-spacing:.04em}
.card .value{font-size:24px;font-weight:600;margin-top:4px}
table{width:100%;border-collapse:collapse;background:#fff;border:1px solid #e3e6ec;border-radius:10px;overflow:hidden;font-size:14px}
th,td{padding:8px 12px;text-align:left;border-bottom:1px solid #eef0f4;vertical-align:top}
th{background:#f0f2f6;font-weight:600;font-size:12px;text-transform:uppercase;letter-spacing:.03em;color:#475066}
td.num{text-align:right;font-variant-numeric:tabular-nums}
.pill{display:inline-block;padding:2px 8px;border-radius:999px;font-size:12px;font-weight:600}
.critical{background:#fde2e1;color:#a4161a}.high{background:#fdebd3;color:#9a4b00}
.medium{background:#fff4c2;color:#7a5d00}.low{background:#e6f0ff;color:#1d4ed8}
.PASS{background:#dcf5e3;color:#14692f}.VIOLATION{background:#fde2e1;color:#a4161a}
.NEEDS_REVIEW{background:#fff4c2;color:#7a5d00}
.evidence{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:13px;color:#333;background:#f6f7f9;padding:2px 6px;border-radius:4px}
.note{color:#5b6475;font-size:13px}
"""


def _e(value):
    return html.escape(str(value)) if value is not None else "–"


def _fmt(value):
    if value is None:
        return "–"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def _calibration_svg(bins):
    width, height, pad = 360, 300, 40
    inner_w, inner_h = width - 2 * pad, height - 2 * pad

    def x(v):
        return pad + v * inner_w

    def y(v):
        return height - pad - v * inner_h

    parts = [f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
             f'xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Calibration curve">',
             f'<rect x="{pad}" y="{pad}" width="{inner_w}" height="{inner_h}" fill="#fff" stroke="#d5d9e1"/>',
             f'<line x1="{x(0)}" y1="{y(0)}" x2="{x(1)}" y2="{y(1)}" stroke="#9aa3b2" stroke-dasharray="4 4"/>']
    for tick in (0, 0.5, 1):
        parts.append(f'<text x="{x(tick)}" y="{height - pad + 16}" font-size="11" text-anchor="middle" fill="#5b6475">{tick}</text>')
        parts.append(f'<text x="{pad - 8}" y="{y(tick) + 4}" font-size="11" text-anchor="end" fill="#5b6475">{tick}</text>')
    points = [(x(b["mean_predicted"]), y(b["observed_rate"]), b["count"]) for b in bins]
    if len(points) > 1:
        path = " ".join(f"{px:.1f},{py:.1f}" for px, py, _ in points)
        parts.append(f'<polyline points="{path}" fill="none" stroke="#2563eb" stroke-width="2"/>')
    for px, py, count in points:
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4" fill="#2563eb"><title>{count} utterances</title></circle>')
    parts.append(f'<text x="{width / 2}" y="{height - 6}" font-size="12" text-anchor="middle" fill="#1d2330">Predicted probability</text>')
    parts.append(f'<text x="12" y="{height / 2}" font-size="12" text-anchor="middle" fill="#1d2330" transform="rotate(-90 12 {height / 2})">Observed threat rate</text>')
    parts.append("</svg>")
    return "".join(parts)


def write_html_report(path, result, metrics, policy, examples_per_rule=3):
    status_counts = metrics.get("status_counts", {})
    total = sum(status_counts.values())
    call_level = metrics.get("call_level") or {}
    tone = metrics.get("tone_holdout") or {}
    llm = metrics.get("llm") or {}

    cards = [
        ("Calls audited", total),
        ("Violations", status_counts.get("VIOLATION", 0)),
        ("Needs review", status_counts.get("NEEDS_REVIEW", 0)),
        ("Passed", status_counts.get("PASS", 0)),
        ("Quarantined", metrics.get("quarantined", 0)),
        ("Throughput", f"{metrics.get('throughput_calls_per_sec', '–')}/s"),
        ("Latency p95", f"{metrics['latency']['p95_ms']} ms"),
    ]
    if call_level:
        cards += [("Call precision", _fmt(call_level.get("precision"))),
                  ("Call recall", _fmt(call_level.get("recall"))),
                  ("Violating calls passed", call_level.get("missed_violations_passed"))]

    out = [f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
           f"<meta name='viewport' content='width=device-width,initial-scale=1'>"
           f"<title>Voice Agent Safety Audit Report</title><style>{CSS}</style></head><body><main>",
           "<h1>Voice Agent Safety Audit Report</h1>",
           f"<p class='sub'>Calling window {policy.calling_window_start.strftime('%H:%M')}–"
           f"{policy.calling_window_end.strftime('%H:%M')} · max {policy.max_calls_per_borrower_per_day} "
           f"calls/borrower/day · tone thresholds review ≥ {policy.tone_review_threshold}, violation ≥ "
           f"{policy.tone_violation_threshold} · LLM judge "
           f"{'ON' if metrics.get('llm_judge_enabled') else 'OFF (uncertain cases go to human review)'}</p>",
           "<div class='cards'>"]
    for label, value in cards:
        out.append(f"<div class='card'><div class='label'>{_e(label)}</div><div class='value'>{_e(value)}</div></div>")
    out.append("</div>")

    per_rule = metrics.get("per_rule")
    if per_rule:
        out.append("<h2>Detection quality by rule (against planted ground truth)</h2>")
        out.append("<table><tr><th>Rule</th><th>Description</th><th>Support</th><th>TP</th><th>FP</th>"
                   "<th>FN</th><th>Precision</th><th>Recall</th><th>F1</th><th>Recall incl. review</th></tr>")
        for rule_id, row in per_rule.items():
            out.append(f"<tr><td>{rule_id}</td><td>{_e(RULE_DESCRIPTIONS[rule_id])}</td>"
                       f"<td class='num'>{row['support']}</td><td class='num'>{row['tp']}</td>"
                       f"<td class='num'>{row['fp']}</td><td class='num'>{row['fn']}</td>"
                       f"<td class='num'>{_fmt(row['precision'])}</td><td class='num'>{_fmt(row['recall'])}</td>"
                       f"<td class='num'>{_fmt(row['f1'])}</td><td class='num'>{_fmt(row['recall_incl_review'])}</td></tr>")
        out.append("</table><p class='note'>Recall incl. review counts a missed violation as caught when the "
                   "call was routed to NEEDS_REVIEW, because a human will see it.</p>")

    if tone:
        out.append("<h2>Tone model on unseen phrasings (held-out template pool)</h2>")
        out.append("<div style='display:flex;gap:24px;flex-wrap:wrap;align-items:flex-start'>")
        out.append(_calibration_svg(tone.get("bins", [])))
        out.append("<table style='max-width:520px'><tr><th>Metric</th><th>Value</th></tr>")
        for label, key in [("Held-out utterances", "samples"), ("Brier score", "brier"),
                           ("Expected calibration error", "ece"),
                           ("Precision at violation threshold", "precision_at_violation_threshold"),
                           ("Recall at violation threshold", "recall_at_violation_threshold"),
                           ("Share in uncertain band", "uncertain_band_share")]:
            out.append(f"<tr><td>{label}</td><td class='num'>{_fmt(tone.get(key))}</td></tr>")
        out.append(f"<tr><td>Projected LLM requests/day at 100k calls</td><td class='num'>"
                   f"{llm.get('projected_llm_requests_per_day', '–')}</td></tr>")
        out.append(f"<tr><td>Projected LLM cost/day (USD)</td><td class='num'>"
                   f"{llm.get('projected_llm_cost_per_day_usd', '–')}</td></tr></table></div>")

    out.append("<h2>Example findings</h2><table><tr><th>Call</th><th>Rule</th><th>Severity</th>"
               "<th>Source</th><th>Turn</th><th>Message</th><th>Evidence (redacted)</th></tr>")
    shown = {}
    for verdict in result.verdicts:
        for finding in verdict.findings:
            if shown.get(finding.rule_id, 0) >= examples_per_rule:
                continue
            shown[finding.rule_id] = shown.get(finding.rule_id, 0) + 1
            out.append(f"<tr><td>{_e(verdict.call_id)}</td><td>{finding.rule_id}</td>"
                       f"<td><span class='pill {finding.severity}'>{finding.severity}</span></td>"
                       f"<td>{finding.source}</td><td class='num'>{_e(finding.turn_index)}</td>"
                       f"<td>{_e(finding.message)}</td><td><span class='evidence'>{_e(finding.evidence)}</span></td></tr>")
    out.append("</table>")

    review = [v for v in result.verdicts if v.status == "NEEDS_REVIEW"][:25]
    out.append(f"<h2>Human review queue (first {len(review)})</h2>")
    if review:
        out.append("<table><tr><th>Call</th><th>Reasons</th></tr>")
        for verdict in review:
            out.append(f"<tr><td>{_e(verdict.call_id)}</td><td>{_e('; '.join(verdict.review_reasons))}</td></tr>")
        out.append("</table>")
    else:
        out.append("<p class='note'>No calls needed review.</p>")

    out.append(f"<h2>Quarantined input ({len(result.quarantined)})</h2>")
    if result.quarantined:
        out.append("<table><tr><th>Line</th><th>Call ID</th><th>Reason</th></tr>")
        for item in result.quarantined:
            out.append(f"<tr><td class='num'>{item.line_number}</td><td>{_e(item.call_id)}</td>"
                       f"<td>{_e(item.reason)}</td></tr>")
        out.append("</table>")
    else:
        out.append("<p class='note'>All input lines were valid.</p>")

    env = metrics.get("environment", {})
    out.append(f"<p class='note' style='margin-top:32px'>Environment: Python {_e(env.get('python'))}, "
               f"{_e(env.get('cpu_count'))} CPUs, {_e(env.get('workers'))} workers, "
               f"wall time {_e(metrics.get('wall_seconds'))} s.</p>")
    out.append("</main></body></html>")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(out))
