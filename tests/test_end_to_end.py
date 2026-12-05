"""End-to-end: generate out-of-sample data, audit it through the CLI,
check output files and minimum quality bars."""

import argparse
import json

from voice_audit import main as cli
from voice_audit.generator import generate_dataset, generate_tone_training_data
from voice_audit.metrics import calibration_table, percentile
from voice_audit.policy import Policy, load_policy


def test_generator_is_seeded_and_pools_are_disjoint():
    a, labels_a = generate_dataset(200, seed=1)
    b, labels_b = generate_dataset(200, seed=1)
    c, _ = generate_dataset(200, seed=2)
    assert a == b and labels_a == labels_b and a != c
    train_texts, _ = generate_tone_training_data(500, seed=3, pool="train")
    test_texts, _ = generate_tone_training_data(500, seed=3, pool="test")
    from voice_audit.generator import THREATS
    assert not set(THREATS["train"]) & set(THREATS["test"])


def test_cli_audit_on_out_of_sample_data(tmp_path, monkeypatch):
    monkeypatch.delenv("LLM_JUDGE_API_KEY", raising=False)
    records, labels = generate_dataset(800, seed=777)  # unseen seed
    calls = tmp_path / "calls.jsonl"
    calls.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\nnot json\n")
    (tmp_path / "labels.json").write_text(json.dumps(labels))

    metrics = cli.cmd_audit(argparse.Namespace(
        input=str(calls), labels=str(tmp_path / "labels.json"), out=str(tmp_path / "out"),
        workers=2, policy=None, no_llm=True))

    for name in ("verdicts.jsonl", "quarantine.jsonl", "metrics.json", "report.html"):
        assert (tmp_path / "out" / name).exists()
    assert metrics["quarantined"] == 1
    assert metrics["input_lines"] == 801

    for rule_id in ("V1", "V2", "V3", "V4", "V5", "V6", "V7"):
        row = metrics["per_rule"][rule_id]
        assert row["precision"] is None or row["precision"] >= 0.95, rule_id
        assert row["recall"] is None or row["recall"] >= 0.95, rule_id
    assert metrics["per_rule"]["V8"]["precision"] >= 0.85
    assert metrics["per_rule"]["V8"]["recall_incl_review"] >= 0.75

    report = (tmp_path / "out" / "report.html").read_text()
    assert "Detection quality by rule" in report and "Quarantined input" in report


def test_policy_file_loading_and_validation(tmp_path):
    path = tmp_path / "policy.json"
    path.write_text(json.dumps({"calling_window_start": "09:00", "max_calls_per_borrower_per_day": 2}))
    policy = load_policy(path)
    assert policy.calling_window_start.hour == 9 and policy.max_calls_per_borrower_per_day == 2
    import pytest
    with pytest.raises(ValueError):
        Policy(tone_review_threshold=0.9, tone_violation_threshold=0.5).validate()


def test_metric_helpers():
    assert percentile([1, 2, 3, 4], 0.5) == 2.5
    table = calibration_table([0.1, 0.9, 0.95, 0.05], [0, 1, 1, 0])
    assert table["brier"] < 0.02 and table["bins"]
