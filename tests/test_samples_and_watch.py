"""Hand-written sample calls give the expected verdicts, and watch mode
audits files as they arrive (including V2 across files and duplicates)."""

import json
import shutil
from pathlib import Path

from voice_audit.auditor import audit_batch
from voice_audit.watcher import watch_folder

SAMPLES = Path(__file__).resolve().parents[1] / "samples"


def test_every_sample_call_gets_expected_verdict(context):
    expected = json.loads((SAMPLES / "expected.json").read_text(encoding="utf-8"))
    lines = (SAMPLES / "calls.jsonl").read_text(encoding="utf-8").splitlines()
    result = audit_batch(lines, context)
    assert len(result.verdicts) == len(expected) and not result.quarantined
    for verdict in result.verdicts:
        want = expected[verdict.call_id]
        assert verdict.status == want["status"], verdict.call_id
        assert sorted({f.rule_id for f in verdict.findings}) == sorted(want["rules"]), verdict.call_id


def _inbox_with(tmp_path, *names):
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    for name in names:
        shutil.copy(SAMPLES / "stream" / name, inbox / name)
    return inbox


def test_watch_flags_fourth_call_across_files_and_quarantines_resend(context, tmp_path):
    inbox = _inbox_with(tmp_path, "batch_1.jsonl", "batch_2.jsonl")
    out = tmp_path / "out"
    printed = []
    results = watch_folder(inbox, out, context, once=True, printer=printed.append)

    first, second = results
    assert [v.status for v in first.verdicts] == ["PASS", "PASS", "PASS"]
    by_id = {v.call_id: v for v in second.verdicts}
    assert {f.rule_id for f in by_id["stream_b200_call4"].findings} == {"V2"}
    assert by_id["stream_b201_call1"].status == "PASS"
    assert [q.call_id for q in second.quarantined] == ["stream_b200_call1"]
    assert "already audited" in second.quarantined[0].reason

    # files moved out of the inbox, outputs written
    assert not list(inbox.glob("*.jsonl"))
    assert sorted(p.name for p in (inbox / "processed").iterdir()) == ["batch_1.jsonl", "batch_2.jsonl"]
    all_verdicts = (out / "all_verdicts.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(all_verdicts) == 5
    assert (out / "batch_2.verdicts.jsonl").exists()
    assert any("stream_b200_call4" in line and "VIOLATION" in line for line in printed)


def test_watch_moves_unreadable_file_to_failed(context, tmp_path):
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    (inbox / "broken.jsonl").write_bytes(b"\xff\xfe\x00 not utf-8 \xc3\x28")
    results = watch_folder(inbox, tmp_path / "out", context, once=True, printer=lambda _: None)
    assert results == []
    assert (inbox / "failed" / "broken.jsonl").exists()


def test_watch_on_empty_inbox_does_nothing(context, tmp_path):
    assert watch_folder(tmp_path / "inbox", tmp_path / "out", context, once=True,
                        printer=lambda _: None) == []
