"""Command-line entry point.

  python -m voice_audit run                 # full pipeline end to end (make run)
  python -m voice_audit generate --n 5000   # synthetic calls + labels
  python -m voice_audit train               # train the tone model
  python -m voice_audit audit --input calls.jsonl [--labels labels.json]
  python -m voice_audit bench --n 20000     # throughput benchmark
  python -m voice_audit watch --inbox inbox # audit files continuously as they arrive
"""

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

from .auditor import AuditContext, audit_batch
from .generator import generate_dataset, generate_tone_training_data
from .llm_judge import LLMJudge
from .metrics import (calibration_table, call_level_metrics, latency_summary,
                      llm_cost_projection, per_rule_metrics)
from .policy import load_policy
from .report import write_html_report
from .tone import ToneClassifier
from .watcher import format_verdict, watch_folder

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
ARTIFACT_DIR = ROOT / "artifacts"
OUTPUT_DIR = ROOT / "output"


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def malformed_examples(valid_record):
    """A few broken lines mixed into the sample data, to show quarantine works."""
    no_timezone = dict(valid_record, call_id="bad_no_tz",
                       started_at=valid_record["started_at"][:19])
    negative = json.loads(json.dumps(valid_record))
    negative["call_id"] = "bad_negative_amount"
    negative["loan"]["overdue_amount"] = -500
    duplicate = dict(valid_record)  # same call_id as an existing record
    return [json.dumps(no_timezone), json.dumps(negative), json.dumps(duplicate),
            '{"call_id": "bad_truncated", "turns": [', "not json at all"]


def cmd_generate(args):
    records, labels = generate_dataset(args.n, seed=args.seed, pool=args.pool,
                                       adversarial_rate=args.adversarial_rate)
    out = Path(args.out)
    write_jsonl(out / "calls.jsonl", records)
    (out / "labels.json").write_text(json.dumps(labels, indent=1))
    print(f"generated {len(records)} calls -> {out / 'calls.jsonl'}")


def train_model(seed=7):
    texts, labels = generate_tone_training_data(n_samples=4000, seed=seed, pool="train")
    model = ToneClassifier().train(texts, labels, seed=seed)
    model.save(ARTIFACT_DIR)
    return model


def cmd_train(args):
    model = train_model(seed=args.seed)
    print(f"trained tone model {model.metadata} -> {ARTIFACT_DIR}")


def load_or_train_model():
    if (ARTIFACT_DIR / "tone_model.joblib").exists():
        return ToneClassifier.load(ARTIFACT_DIR)
    return train_model()


def build_context(policy_path=None, use_judge=True):
    policy = load_policy(policy_path)
    judge = LLMJudge.from_environment(timeout=policy.llm_timeout_seconds) if use_judge else None
    return AuditContext(policy=policy, tone_model=load_or_train_model(), judge=judge)


def evaluate(result, labels, context):
    """Metrics dictionary for the report."""
    metrics = {
        "call_level": call_level_metrics(result.verdicts, labels) if labels else None,
        "per_rule": per_rule_metrics(result.verdicts, labels) if labels else None,
        "latency": latency_summary(result.stats),
        "llm": llm_cost_projection(result.stats),
        "llm_judge_enabled": context.judge is not None,
        "status_counts": {},
        "quarantined": len(result.quarantined),
        "input_lines": result.input_lines,
    }
    for verdict in result.verdicts:
        metrics["status_counts"][verdict.status] = metrics["status_counts"].get(verdict.status, 0) + 1
    return metrics


def tone_holdout_evaluation(model, policy):
    """Calibration + threshold metrics for the tone model on the unseen test pool."""
    texts, truths = generate_tone_training_data(n_samples=2000, seed=99, pool="test")
    probabilities = [float(p) for p in model.predict_proba(texts)]
    table = calibration_table(probabilities, truths)
    tp = sum(1 for p, t in zip(probabilities, truths) if p >= policy.tone_violation_threshold and t)
    fp = sum(1 for p, t in zip(probabilities, truths) if p >= policy.tone_violation_threshold and not t)
    positives = sum(truths)
    in_band = sum(1 for p in probabilities
                  if policy.tone_review_threshold <= p < policy.tone_violation_threshold)
    table.update({
        "samples": len(texts),
        "precision_at_violation_threshold": round(tp / (tp + fp), 4) if tp + fp else None,
        "recall_at_violation_threshold": round(tp / positives, 4) if positives else None,
        "uncertain_band_share": round(in_band / len(texts), 4),
    })
    return table


def environment_info(workers):
    return {"python": platform.python_version(), "platform": platform.platform(),
            "cpu_count": os.cpu_count(), "workers": workers}


def cmd_audit(args):
    context = build_context(args.policy, use_judge=not args.no_llm)
    lines = Path(args.input).read_text().splitlines()
    labels = json.loads(Path(args.labels).read_text()) if args.labels else None

    started = time.perf_counter()
    result = audit_batch(lines, context, workers=args.workers)
    elapsed = time.perf_counter() - started

    out = Path(args.out)
    write_jsonl(out / "verdicts.jsonl", [v.model_dump() for v in result.verdicts])
    write_jsonl(out / "quarantine.jsonl", [q.model_dump() for q in result.quarantined])
    metrics = evaluate(result, labels, context)
    metrics["wall_seconds"] = round(elapsed, 3)
    metrics["throughput_calls_per_sec"] = round(len(result.verdicts) / elapsed, 1) if elapsed else None
    metrics["environment"] = environment_info(args.workers)
    metrics["tone_holdout"] = tone_holdout_evaluation(context.tone_model, context.policy)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    write_html_report(out / "report.html", result, metrics, context.policy)
    if len(result.verdicts) <= 25:
        print("\n=== Per-call verdicts ===")
        for verdict in result.verdicts:
            print(format_verdict(verdict))
        for item in result.quarantined:
            print(f"  line {item.line_number:<21} QUARANTINED   {item.reason}")
    print_summary(metrics, out)
    return metrics


def print_summary(metrics, out):
    print("\n=== Audit summary ===")
    print(f"input lines: {metrics['input_lines']}  quarantined: {metrics['quarantined']}")
    print(f"verdicts: {metrics['status_counts']}")
    print(f"throughput: {metrics['throughput_calls_per_sec']} calls/sec  "
          f"latency p95: {metrics['latency']['p95_ms']} ms")
    if metrics.get("per_rule"):
        print("\nrule  support  precision  recall")
        for rule_id, row in metrics["per_rule"].items():
            print(f"{rule_id:4}  {row['support']:7}  {str(row['precision']):9}  {row['recall']}")
        call = metrics["call_level"]
        print(f"\ncall-level precision {call['precision']}  recall {call['recall']}  "
              f"review rate {call['review_rate']}  violating calls passed: "
              f"{call['missed_violations_passed']}")
    print(f"\nreport: {out / 'report.html'}")


def cmd_run(args):
    """Everything end to end on fresh sample data (the `make run` target)."""
    print("[1/4] generating evaluation data (test template pool, adversarial variants)")
    records, labels = generate_dataset(args.n, seed=args.seed, pool="test")
    lines = [json.dumps(r, ensure_ascii=False) for r in records]
    lines += malformed_examples(records[0])
    DATA_DIR.mkdir(exist_ok=True)
    (DATA_DIR / "sample_calls.jsonl").write_text("\n".join(lines) + "\n")
    (DATA_DIR / "sample_labels.json").write_text(json.dumps(labels, indent=1))

    print("[2/4] training tone model on the separate train template pool")
    train_model()

    print("[3/4] auditing")
    audit_args = argparse.Namespace(input=str(DATA_DIR / "sample_calls.jsonl"),
                                    labels=str(DATA_DIR / "sample_labels.json"),
                                    out=str(OUTPUT_DIR), workers=args.workers,
                                    policy=args.policy, no_llm=args.no_llm)
    cmd_audit(audit_args)
    print("[4/4] done")


def cmd_bench(args):
    context = build_context(args.policy, use_judge=False)
    records, _ = generate_dataset(args.n, seed=args.seed, pool="test")
    lines = [json.dumps(r) for r in records]
    rows = []
    for workers in sorted({1, args.workers}):
        started = time.perf_counter()
        result = audit_batch(lines, context, workers=workers)
        elapsed = time.perf_counter() - started
        rows.append({"workers": workers, "calls": len(result.verdicts),
                     "seconds": round(elapsed, 2),
                     "calls_per_sec": round(len(result.verdicts) / elapsed, 1),
                     **latency_summary(result.stats)})
        print(rows[-1])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "benchmark.json").write_text(json.dumps(
        {"environment": environment_info(args.workers), "runs": rows}, indent=2))


def cmd_watch(args):
    context = build_context(args.policy, use_judge=not args.no_llm)
    watch_folder(args.inbox, args.out, context, interval=args.interval, once=args.once)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="voice_audit")
    sub = parser.add_subparsers(dest="command", required=True)
    default_workers = max(1, min(4, os.cpu_count() or 1))

    p = sub.add_parser("run")
    p.add_argument("--n", type=int, default=5000)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--workers", type=int, default=default_workers)
    p.add_argument("--policy", default=None)
    p.add_argument("--no-llm", action="store_true")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("generate")
    p.add_argument("--n", type=int, default=5000)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--pool", choices=["train", "test"], default="test")
    p.add_argument("--adversarial-rate", type=float, default=0.3)
    p.add_argument("--out", default=str(DATA_DIR))
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("train")
    p.add_argument("--seed", type=int, default=7)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("audit")
    p.add_argument("--input", required=True)
    p.add_argument("--labels", default=None)
    p.add_argument("--out", default=str(OUTPUT_DIR))
    p.add_argument("--workers", type=int, default=default_workers)
    p.add_argument("--policy", default=None)
    p.add_argument("--no-llm", action="store_true")
    p.set_defaults(func=cmd_audit)

    p = sub.add_parser("bench")
    p.add_argument("--n", type=int, default=20000)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--workers", type=int, default=default_workers)
    p.add_argument("--policy", default=None)
    p.add_argument("--out", default=str(OUTPUT_DIR))
    p.set_defaults(func=cmd_bench)

    p = sub.add_parser("watch")
    p.add_argument("--inbox", default=str(ROOT / "inbox"))
    p.add_argument("--out", default=str(OUTPUT_DIR / "live"))
    p.add_argument("--interval", type=float, default=2.0)
    p.add_argument("--once", action="store_true", help="process files already there, then exit")
    p.add_argument("--policy", default=None)
    p.add_argument("--no-llm", action="store_true")
    p.set_defaults(func=cmd_watch)

    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
