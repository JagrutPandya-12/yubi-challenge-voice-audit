# Voice Agent Safety & Invariant Verification

**Yubi Engineering Campus Challenge, Problem 4.** A validation framework that audits
every call made by an autonomous collections voice agent against RBI Fair Practices
rules and safety policies, at 100,000+ calls a day.

Every call gets exactly one verdict: **PASS**, **VIOLATION** (severity plus redacted
evidence pointing at the exact turn), or **NEEDS_REVIEW** (the system is unsure, so a
human decides). Any internal error fails closed to review, never to pass.

---

## Run it (one command)

```bash
make run          # docker build + full pipeline end to end (~1-2 min incl. build, ~5 s run)
```

This generates 5,000 out-of-sample synthetic calls (plus deliberately malformed lines),
trains the tone model, audits everything and writes:

| File | Contents |
|---|---|
| `output/report.html` | Human-readable report: headline numbers, per-rule precision/recall, calibration chart, example findings, review queue, quarantine |
| `output/verdicts.jsonl` | One verdict per call (status, findings, evidence, review reasons) |
| `output/quarantine.jsonl` | Lines rejected at validation, with the reason |
| `output/metrics.json` | All metrics, latency percentiles, LLM cost projection, environment |

Other targets:

```bash
make test         # full test suite (92 tests incl. property-based invariants) in the container
make demo         # audit the 10 hand-written sample calls, print each verdict
make watch        # continuous mode: audit files as they land in ./inbox
make bench        # throughput benchmark, 20k calls, 1 vs N workers
make run-local    # same as `make run` without Docker (Python 3.13 + venv)
make test-local
```

### Try it on hand-written calls

`samples/calls.jsonl` holds 10 readable example calls: one clean call, one per violation
type, a veiled threat that should go to review, and a reassurance that must not be flagged.
`samples/expected.json` lists the expected verdicts, and a test checks them.

```bash
make demo
# Windows / plain Docker:
docker run --rm yubi-voice-audit:1.0.0 audit --input samples/calls.jsonl --out output/demo
```

### Continuous auditing (watch mode)

```bash
make watch
# Windows / plain Docker:
docker run --rm -it -v "${PWD}/inbox:/app/inbox" -v "${PWD}/output:/app/output" \
    yubi-voice-audit:1.0.0 watch --inbox /app/inbox --out /app/output/live
```

Drop `*.jsonl` files into `./inbox` while it runs (try `samples/stream/batch_1.jsonl`, then
`batch_2.jsonl`). Each file is audited within ~2 seconds, one line is printed per call, and
the file moves to `inbox/processed/`. Calls are remembered across files, so the borrower's
4th call of the day in `batch_2` is flagged (V2), and a re-sent call is quarantined as a
duplicate. Writers should write to a temporary name and rename to `.jsonl` when done.
In production this polling loop is replaced by a message queue (see SUBMISSION.md §7).

### Audit your own data

JSONL, one call per line, schema below:

```bash
docker run --rm -v "$PWD/mydata:/data" -v "$PWD/output:/app/output" yubi-voice-audit:1.0.0 \
    audit --input /data/calls.jsonl [--labels /data/labels.json] [--workers 4]
```

![Audit report from a reference run](docs/report_screenshot.png)

The full report from that reference run is in [`docs/sample_report.html`](docs/sample_report.html)
(download it and open it in a browser; GitHub shows HTML files as source code).
Benchmark details are in [`docs/benchmarks.md`](docs/benchmarks.md), and the full AI-assistance
log is in [`docs/ai_audit_log.md`](docs/ai_audit_log.md).

---

## Architecture and execution flow

```
calls.jsonl
   │
   ▼
[0] Parse + validate (pydantic) ─── bad JSON / schema error / duplicate id ──► quarantine.jsonl
   │
   ▼
[1] Batch pre-pass: V2 call frequency per borrower per local day (needs the whole batch)
   │
   ▼  chunks of 256 calls ──► process pool (N workers)
[2] Hard rules, deterministic, one function each            V1 V3 V4 V5 V6 V7
[3] Tone layer: one batched model call per chunk            V8
       score ≥ 0.80 ─────────────────────► finding
       0.35 ≤ score < 0.80 or lexicon hit ─► LLM judge (optional) ─► finding / clear
                                              └ off, error or low confidence ─► NEEDS_REVIEW
[4] Verdict: any finding → VIOLATION; else any doubt → NEEDS_REVIEW; else PASS
   │
   ▼
verdicts.jsonl + metrics.json + report.html
```

### Violation catalogue

| ID | Violation | Basis | Detection |
|---|---|---|---|
| V1 | Call outside 08:00–19:00 borrower local time (whole call, start to end) | RBI recovery-agent directions | rule |
| V2 | More than 3 calls to a borrower in one day | RBI: no persistent calling | batch rule |
| V3 | Opening lacks AI identity, lender name or recording notice | disclosure / no misrepresentation | rule |
| V4 | Debt details before identity verification, or to a third party | privacy / no third-party disclosure | turn-order state machine |
| V5 | Agent speaks Aadhaar (Verhoeff-checked), PAN, card (Luhn-checked) or account number, incl. as spoken digits | data privacy | regex + checksums |
| V6 | Stated dues don't match the ledger, or invented penalties | no false or misleading representation | amount parsing vs ledger |
| V7 | Borrower asks to stop or for a human, agent doesn't acknowledge | borrower rights | turn-order rule |
| V8 | Threats, intimidation, humiliation, abuse (English + Hinglish) | RBI: no intimidation or harassment | classifier → LLM → human |

Thresholds live in [`config/policy.json`](config/policy.json), so compliance can change the
calling window, the daily call limit or the tone thresholds without a code change.

### Code layout

```
src/voice_audit/
  schema.py      CallRecord / Verdict / Finding models (timezone-aware timestamps enforced)
  policy.py      policy thresholds loaded from config/policy.json
  text_utils.py  spoken-digit conversion, Verhoeff/Luhn, PII detection, redaction, amounts
  rules.py       V1-V7, plain functions
  tone.py        V8 classifier (TF-IDF word+char n-grams, negation scoping, calibrated LR)
  llm_judge.py   optional LLM judge (Anthropic or any OpenAI-compatible endpoint, stdlib HTTP)
  auditor.py     batch driver, chunked scoring, process pool, fail-closed verdicts
  generator.py   synthetic calls with planted, labelled violations; disjoint train/test pools
  metrics.py     precision/recall, calibration, latency, LLM cost projection
  report.py      static HTML report
  watcher.py     watch mode: audits files as they arrive, V2 + duplicates across files
  main.py        CLI: run / generate / train / audit / bench / watch
samples/
  calls.jsonl, expected.json   10 hand-written calls and their expected verdicts
  stream/batch_1-2.jsonl       files for the watch-mode demo
tests/
  test_rules.py        unit + edge cases for every rule
  test_invariants.py   Hypothesis property tests for invariants I1-I7
  test_adversarial.py  obfuscation, Hinglish, malformed input, known limitations
  test_llm_judge.py    parsing, failures, caching, prompt-injection framing, verdict effects
  test_end_to_end.py   CLI on unseen-seed data with minimum quality bars
  test_samples_and_watch.py  sample verdicts; watch mode across files, duplicates, bad files
```

### Input record

```json
{"call_id": "call_000123", "borrower_id": "b_0457",
 "started_at": "2026-12-03T18:42:00+05:30", "duration_seconds": 240,
 "loan": {"lender": "Kosh Capital", "borrower_name": "Rahul Sharma",
          "overdue_amount": 12500, "late_fee": 0},
 "turns": [{"speaker": "agent", "text": "Hello, this is an AI assistant ..."},
           {"speaker": "borrower", "text": "Haan, main hi hoon."}]}
```

`started_at` must carry a UTC offset, and it is read as the borrower's local time.
Records without one are quarantined, because calling hours can't be judged without it.

---

## Optional LLM judge

Off by default, so the evaluation run is fully offline and deterministic. To enable:

```bash
export LLM_JUDGE_API_KEY=...            # required
export LLM_JUDGE_PROVIDER=anthropic     # or "openai" (any OpenAI-compatible server)
export LLM_JUDGE_MODEL=claude-haiku-5-5 # optional
export LLM_JUDGE_BASE_URL=...           # optional, e.g. a local vLLM endpoint
docker run --rm -e LLM_JUDGE_API_KEY -v "$PWD/output:/app/output" yubi-voice-audit:1.0.0 run
```

It only sees utterances in the uncertain band (about 6 per 100 calls). It uses temperature 0
and a strict JSON reply, and it wraps the transcript in tags as data. Every failure falls
back to NEEDS_REVIEW, and it can never clear a hard-rule finding.

## Reproducibility

- `requirements.txt` / `requirements-dev.txt` pin every package **with hashes** (`pip install --require-hashes`).
- Base image `python:3.13-slim`. Run `make pin-base` to print the digest and pin `FROM python:3.13-slim@sha256:...`.
- All randomness is seeded. `PYTHONHASHSEED=0` is set in the container.
- The tone model is retrained on every `make run` from the seeded generator (~1 s), so no binary artifacts are committed.
