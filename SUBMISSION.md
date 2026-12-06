**Submission Header:** Problem 4 – AI Voice Agent Safety & Invariant Verification
**Candidate Name:** Jagrut Pandya
**Institution & Roll Identifier:** Vellore Institute of Technology, Vellore | 23BCT0246
**GitHub Repository Link:** https://github.com/JagrutPandya-12/yubi-challenge-voice-audit
**Target Commit Hash:** 125cfae1334032ddd6d58788dd99c10e79c4f0e8

## 1. Problem Definition
An agent makes ~100k collections calls a day. One threatening, out-of-hours or privacy-leaking call is an RBI compliance incident, so sampling 2% isn't enough. Every call needs an evidenced verdict; uncertainty or failure must never pass silently.

## 2. Solution Approach with Use Case
1. JSONL transcripts plus metadata arrive; invalid records are quarantined with a reason.
2. Seven deterministic rules (V1–V7) check what can be checked exactly.
3. A calibrated classifier scores tone (V8); uncertain utterances go to an optional LLM judge, then a human.
4. Each call gets one verdict (PASS / VIOLATION / NEEDS_REVIEW) with redacted evidence at the exact turn.

**Use case:** an analyst feeds the day's transcripts (batch or `watch`) and reviews only flagged calls.

**Trade-off:** rules first, ML second, LLM last. Rules are exact, free and explainable; the costly, non-deterministic LLM sees ~6% of calls and never overrides hard rules.

## 3. User Interface Design
HTML report (metrics, calibration, findings, review queue, quarantine); `verdicts.jsonl` for machines; `watch` mode audits files on arrival.

## 4. System Architecture & Technical Approach
- **Formulation:** policy = predicates `Vi(call)`; VIOLATION if any fires, NEEDS_REVIEW if any is undecidable, else PASS.
- **V4/V7** are state machines over turn order (verified / third-party / opt-out pending). **V5** converts spoken digits before matching and validates Aadhaar (Verhoeff) and cards (Luhn).
- **V8:** TF-IDF word and character n-grams, sigmoid-calibrated logistic regression, negation scoping (`no one will come` → `neg_come`). Chosen over a transformer: ~1 s training, offline sub-millisecond inference, calibrated probabilities driving the three-way threshold.
- **Throughput:** V2 is a batch pre-pass; then 256-call chunks run across a process pool, one batched model call per chunk.
- **Data:** a seeded generator plants labelled violations. The tone model trains and is evaluated on disjoint template pools, with adversarial test variants (`j a i l`, `p0lice`, Hinglish, spoken PII, `12.5k`).

## 5. Invariants, Concurrency & Edge Conditions
Hypothesis property tests (random calls, unicode, garbage lines) verify: **I1** one verdict or quarantine entry per line (also asserted at runtime); **I2** crashing rule/model/judge never yields PASS; **I3** out-of-hours always VIOLATION; **I4** adding a violation never removes findings; **I5** identical results across reruns, input orders, worker counts; **I6** findings cite real turns with evidence; **I7** raw Aadhaar/PAN/card never in output.

Edge cases: calls overrunning 19:00, UTC timestamps, third-party pickups, negated penalties, empty/400-turn transcripts, prompt injection at the judge. **92 tests pass**; one documented xfail (amounts in words).

## 6. Empirical Benchmarks & Performance Metrics
2-vCPU VM, Python 3.13, 5,000 out-of-sample calls (seed 2026), LLM judge off.

| Metric | Value |
|---|---|
| Rules V1–V7 precision / recall | 1.00 / 1.00 |
| V8 precision / recall / recall incl. review | 1.00 / 0.83 / 0.92 |
| Call-level precision / recall / review rate | 1.00 / 0.98 / 2.2% |
| Tone model on held-out phrasings: Brier / ECE | 0.052 / 0.074 |
| Throughput, 1 worker / 2 workers (20k calls) | 1,667 / 2,755 calls/s |
| p95 latency per call (6× faster than per-call scoring) | 0.73 ms |
| Projected LLM load at 100k calls/day | ~6,200 requests ≈ $2.46/day |

**Caveat:** rule scores come from synthetic data whose phrasing I designed. Real speech-to-text noise will lower recall. The 8 missed violations are euphemistic threats, the gap the LLM layer closes.

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-offs:** TF-IDF over transformers (fast, calibrated, offline; weaker on semantics). Regex rules over learned ones (exact, auditable; brittle to novel phrasing, mitigated by review routing). Transcript-only (cheap; blind to voice tone).
- **At 10×** (1M calls/day ≈ 12/s), CPU is not the limit: one core handles ~1,600 calls/s. The bottlenecks are **V2 state** (an in-memory batch pass can't serve streaming) and **LLM volume** (~62k requests/day).
- **Remediation:** Kafka partitioned by borrower_id, Redis V2 counters with per-day TTL, stateless horizontally scaled workers, a batched cached LLM queue, and a distilled multilingual classifier to shrink the uncertain band.

## 8. AI Assistance Audit Log
**Tools:** Claude Sonnet 5.5 / Opus 5.5 (Anthropic): code, tests, doc drafts. I reviewed and ran all code.

**Flaw:** the AI's opt-out acknowledgement regex contained a bare `connect(ing)? you`; V7 recall was 0.90. In missed calls the borrower said "Don't call this number again" and the agent replied "I can connect you with our hardship team", which the regex accepted as compliance. **Fix:** require a human target (`connect you to a human/colleague/supervisor`) plus a regression test. Recall went back to 1.00.

Also caught: negated reassurances flagged as threats (fixed by negation scoping) and empty evidence on silent turns (property test I6).
