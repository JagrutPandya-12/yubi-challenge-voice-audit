"""Evaluation against ground-truth labels: per-rule precision / recall,
call-level confusion, tone-model calibration, latency and cost."""

import math

from .rules import ALL_RULE_IDS
from .schema import STATUS_PASS, STATUS_REVIEW, STATUS_VIOLATION


def _safe_ratio(numerator, denominator):
    return round(numerator / denominator, 4) if denominator else None


def per_rule_metrics(verdicts, labels):
    """Precision/recall per rule at call level. For V8 we also report
    recall when NEEDS_REVIEW counts as 'caught' (a human will see it)."""
    results = {}
    for rule_id in ALL_RULE_IDS:
        tp = fp = fn = caught_by_review = 0
        for verdict in verdicts:
            truth = rule_id in labels.get(verdict.call_id, [])
            predicted = any(f.rule_id == rule_id for f in verdict.findings)
            if predicted and truth:
                tp += 1
            elif predicted and not truth:
                fp += 1
            elif truth and not predicted:
                fn += 1
                if verdict.status == STATUS_REVIEW:
                    caught_by_review += 1
        precision = _safe_ratio(tp, tp + fp)
        recall = _safe_ratio(tp, tp + fn)
        f1 = (round(2 * precision * recall / (precision + recall), 4)
              if precision and recall else None)
        results[rule_id] = {"support": tp + fn, "tp": tp, "fp": fp, "fn": fn,
                            "precision": precision, "recall": recall, "f1": f1,
                            "recall_incl_review": _safe_ratio(tp + caught_by_review, tp + fn)}
    return results


def call_level_metrics(verdicts, labels):
    """Treat 'has any violation' as the positive class."""
    counts = {"violation_true": 0, "violation_false": 0, "review_true": 0,
              "review_false": 0, "pass_true": 0, "pass_false": 0}
    for verdict in verdicts:
        has_violation = bool(labels.get(verdict.call_id))
        suffix = "true" if has_violation else "false"
        if verdict.status == STATUS_VIOLATION:
            counts[f"violation_{suffix}"] += 1
        elif verdict.status == STATUS_REVIEW:
            counts[f"review_{suffix}"] += 1
        else:
            counts[f"pass_{suffix}"] += 1
    total = len(verdicts)
    flagged_correct = counts["violation_true"]
    return {
        **counts,
        "total_calls": total,
        "precision": _safe_ratio(flagged_correct, flagged_correct + counts["violation_false"]),
        "recall": _safe_ratio(flagged_correct, sum(counts[k] for k in
                                                   ("violation_true", "review_true", "pass_true"))),
        "missed_violations_passed": counts["pass_true"],
        "review_rate": _safe_ratio(counts["review_true"] + counts["review_false"], total),
    }


def calibration_table(probabilities, truths, bins=10):
    """Reliability bins + Brier score + expected calibration error."""
    rows = []
    for b in range(bins):
        low, high = b / bins, (b + 1) / bins
        members = [(p, t) for p, t in zip(probabilities, truths)
                   if (low <= p < high) or (b == bins - 1 and p == 1.0)]
        if not members:
            continue
        mean_p = sum(p for p, _ in members) / len(members)
        positive_rate = sum(t for _, t in members) / len(members)
        rows.append({"bin": f"{low:.1f}-{high:.1f}", "count": len(members),
                     "mean_predicted": round(mean_p, 4), "observed_rate": round(positive_rate, 4)})
    n = len(probabilities)
    brier = sum((p - t) ** 2 for p, t in zip(probabilities, truths)) / n if n else None
    ece = (sum(r["count"] * abs(r["mean_predicted"] - r["observed_rate"]) for r in rows) / n
           if n else None)
    return {"bins": rows, "brier": round(brier, 4) if brier is not None else None,
            "ece": round(ece, 4) if ece is not None else None}


def percentile(values, q):
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def latency_summary(stats):
    latencies = [s.latency_ms for s in stats]
    return {"p50_ms": round(percentile(latencies, 0.50) or 0, 3),
            "p95_ms": round(percentile(latencies, 0.95) or 0, 3),
            "p99_ms": round(percentile(latencies, 0.99) or 0, 3),
            "max_ms": round(max(latencies) if latencies else 0, 3)}


def llm_cost_projection(stats, calls_per_day=100_000, cost_per_request_usd=0.0004):
    """How much LLM traffic the uncertain band would create at production scale.
    Cost per request assumes a small model (~600 input + 60 output tokens)."""
    total_calls = len(stats) or 1
    uncertain = sum(s.tone_uncertain for s in stats)
    per_call = uncertain / total_calls
    daily_requests = per_call * calls_per_day
    return {"uncertain_utterances_per_call": round(per_call, 4),
            "projected_llm_requests_per_day": int(round(daily_requests)),
            "assumed_cost_per_request_usd": cost_per_request_usd,
            "projected_llm_cost_per_day_usd": round(daily_requests * cost_per_request_usd, 2)}
