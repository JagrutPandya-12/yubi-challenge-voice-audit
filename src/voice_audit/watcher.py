"""Watch mode: audit call files continuously, as they arrive.

  python -m voice_audit watch --inbox inbox --out output/live

Every few seconds the watcher looks in the inbox folder for *.jsonl files.
Each new file is audited straight away:
  * one line per call is printed (status + findings),
  * verdicts are written to <out>/<file name>.verdicts.jsonl and appended
    to <out>/all_verdicts.jsonl,
  * the file is moved to inbox/processed/ (or inbox/failed/ if unreadable),
    so it is never audited twice.

Calls from earlier files are remembered, so:
  * V2 (more than 3 calls per borrower per day) works ACROSS files: the 4th
    call is flagged even if calls 1-3 arrived in an earlier file,
  * a call_id that was already audited is quarantined as a duplicate.

Writers should write to a temporary name and rename to .jsonl when done
(rename is atomic). As an extra guard, files modified in the last second
are left for the next poll, so a half-written file is not read.

Known limitation: if a call arrives late (after later calls of the same
day were already audited), earlier verdicts are not revised.
"""

import json
import time
from datetime import timedelta
from pathlib import Path

from .auditor import audit_batch

HISTORY_DAYS = 2


def format_verdict(verdict):
    if verdict.findings:
        details = "; ".join(f"{f.rule_id} ({f.severity}): {f.message}" for f in verdict.findings)
    elif verdict.review_reasons:
        details = "; ".join(verdict.review_reasons)
    else:
        details = "no issues found"
    return f"  {verdict.call_id:<26} {verdict.status:<13} {details}"


def _move(path, folder):
    folder.mkdir(exist_ok=True)
    target = folder / path.name
    counter = 1
    while target.exists():
        target = folder / f"{path.stem}_{counter}{path.suffix}"
        counter += 1
    path.replace(target)
    return target


def _prune_history(history):
    """Keep only recent calls, so memory stays bounded in a long-running watcher."""
    if not history:
        return history
    newest = max(call.started_at.date() for call in history)
    cutoff = newest - timedelta(days=HISTORY_DAYS - 1)
    return [call for call in history if call.started_at.date() >= cutoff]


def _append_jsonl(path, rows):
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def process_file(path, context, out_dir, history, printer=print):
    """Audit one file. Returns (result or None, updated history)."""
    inbox = path.parent
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as error:
        moved = _move(path, inbox / "failed")
        printer(f"[{path.name}] could not read file ({type(error).__name__}); moved to {moved}")
        return None, history

    result = audit_batch(lines, context, history=history)

    verdict_rows = [v.model_dump() for v in result.verdicts]
    quarantine_rows = [q.model_dump() for q in result.quarantined]
    (out_dir / f"{path.stem}.verdicts.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in verdict_rows), encoding="utf-8")
    _append_jsonl(out_dir / "all_verdicts.jsonl", verdict_rows)
    if quarantine_rows:
        _append_jsonl(out_dir / "all_quarantine.jsonl",
                      [dict(row, source_file=path.name) for row in quarantine_rows])

    counts = {}
    for verdict in result.verdicts:
        counts[verdict.status] = counts.get(verdict.status, 0) + 1
    printer(f"[{path.name}] {len(result.verdicts)} calls audited {counts}, "
            f"{len(result.quarantined)} quarantined")
    for verdict in result.verdicts:
        printer(format_verdict(verdict))
    for item in result.quarantined:
        printer(f"  line {item.line_number:<21} QUARANTINED   {item.reason}")

    _move(path, inbox / "processed")
    history = _prune_history(history + result.records)
    return result, history


def watch_folder(inbox, out_dir, context, interval=2.0, once=False, printer=print):
    """Poll the inbox and audit new files. once=True: process what is there, then stop."""
    inbox = Path(inbox)
    out_dir = Path(out_dir)
    inbox.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    history = []
    results = []

    printer(f"Watching {inbox} for *.jsonl files (every {interval:g}s). Press Ctrl+C to stop.")
    try:
        while True:
            now = time.time()
            for path in sorted(p for p in inbox.glob("*.jsonl") if p.is_file()):
                if not once and now - path.stat().st_mtime < 1.0:
                    continue  # may still be being written; pick it up next poll
                result, history = process_file(path, context, out_dir, history, printer)
                if result is not None:
                    results.append(result)
            if once:
                break
            time.sleep(interval)
    except KeyboardInterrupt:
        printer("Stopped.")
    return results
