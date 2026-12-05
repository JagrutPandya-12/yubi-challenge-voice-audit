"""Runs every layer on every call and produces exactly one verdict per call.

Pipeline for a batch:
  1. Parse + validate each JSON line. Bad lines and duplicate call_ids
     go to quarantine with a reason. Nothing is silently dropped.
  2. Batch pre-pass: V2 call frequency (needs to see all calls).
  3. Per call (in parallel if workers > 1):
       hard rules V1, V3-V7  ->  tone layer V8 (classifier, optional LLM)
  4. Verdict: any finding -> VIOLATION; else any doubt -> NEEDS_REVIEW;
     else PASS.

Fail-closed: if a rule, the model or the judge raises an error, the call
gets NEEDS_REVIEW with the reason. An error can never produce a PASS.
"""

import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

from pydantic import ValidationError

from .rules import PER_CALL_RULES, check_call_frequency
from .schema import (SEVERITY_ORDER, STATUS_PASS, STATUS_REVIEW, STATUS_VIOLATION,
                     CallRecord, Finding, QuarantinedRecord, Verdict)
from .text_utils import evidence_text, normalize_for_tone
from .tone import lexicon_hit


@dataclass
class AuditContext:
    policy: object
    tone_model: object = None
    judge: object = None


@dataclass
class CallStats:
    latency_ms: float = 0.0
    tone_utterances: int = 0
    tone_uncertain: int = 0
    llm_requests: int = 0
    llm_decided: int = 0


@dataclass
class AuditResult:
    verdicts: list = field(default_factory=list)
    quarantined: list = field(default_factory=list)
    stats: list = field(default_factory=list)
    records: list = field(default_factory=list)
    input_lines: int = 0


# ---------------------------------------------------------------------------
# Step 1: parsing and validation
# ---------------------------------------------------------------------------

def parse_records(lines, known_ids=None):
    """Return (records, quarantined, non_empty_line_count).

    known_ids: call_ids already audited in earlier batches (watch mode).
    A call_id that was already audited is quarantined as a duplicate.
    """
    records = []
    quarantined = []
    seen_ids = set(known_ids or ())
    non_empty = 0

    for line_number, line in enumerate(lines, start=1):
        line = line.strip()
        if not line:
            continue
        non_empty += 1
        call_id = None
        try:
            raw = json.loads(line)
            if isinstance(raw, dict):
                call_id = raw.get("call_id") if isinstance(raw.get("call_id"), str) else None
            record = CallRecord.model_validate(raw)
        except json.JSONDecodeError as error:
            quarantined.append(QuarantinedRecord(line_number=line_number,
                                                 reason=f"invalid JSON: {error.msg}"))
            continue
        except ValidationError as error:
            first = error.errors()[0]
            where = ".".join(str(part) for part in first["loc"]) or "record"
            quarantined.append(QuarantinedRecord(line_number=line_number, call_id=call_id,
                                                 reason=f"schema error at {where}: {first['msg']}"))
            continue

        if record.call_id in seen_ids:
            quarantined.append(QuarantinedRecord(line_number=line_number, call_id=record.call_id,
                                                 reason="duplicate call_id (already audited)"))
            continue
        seen_ids.add(record.call_id)
        records.append(record)

    return records, quarantined, non_empty


# ---------------------------------------------------------------------------
# Step 3b: tone layer (V8)
# ---------------------------------------------------------------------------

def assess_tone(call, context, stats, precomputed_scores=None):
    findings = []
    review_reasons = []
    agent_turns = [(index, turn) for index, turn in enumerate(call.turns)
                   if turn.speaker == "agent"]
    if not agent_turns:
        return findings, review_reasons
    if context.tone_model is None:
        return findings, ["tone model unavailable: V8 not checked"]

    policy = context.policy
    texts = [turn.text for _, turn in agent_turns]
    if precomputed_scores is not None and len(precomputed_scores) == len(texts):
        probabilities = precomputed_scores
    else:
        probabilities = context.tone_model.predict_proba(texts)
    stats.tone_utterances += len(texts)

    for (index, turn), probability in zip(agent_turns, probabilities):
        probability = float(probability)
        if probability >= policy.tone_violation_threshold:
            findings.append(Finding(
                rule_id="V8", severity="high", source="classifier", turn_index=index,
                message=f"Threatening/abusive language (model score {probability:.2f})",
                evidence=evidence_text(turn.text)))
            continue

        uncertain = (probability >= policy.tone_review_threshold
                     or lexicon_hit(normalize_for_tone(turn.text)))
        if not uncertain:
            continue

        stats.tone_uncertain += 1
        decided = None
        if context.judge is not None:
            stats.llm_requests += 1
            earlier = [f"{t.speaker}: {t.text}" for t in call.turns[:index]]
            result = context.judge.judge(turn.text, earlier)
            if result is not None and result.confidence >= policy.llm_min_confidence:
                decided = result
                stats.llm_decided += 1

        if decided is None:
            review_reasons.append(f"V8 uncertain tone at turn {index} (model score "
                                  f"{probability:.2f}); needs human review")
        elif decided.violation:
            findings.append(Finding(
                rule_id="V8", severity="high", source="llm", turn_index=index,
                message=f"Threatening/abusive language (LLM judge: {decided.reason})",
                evidence=evidence_text(turn.text)))
        # else: the judge confidently cleared this utterance.

    return findings, review_reasons


# ---------------------------------------------------------------------------
# Step 3 + 4: one call -> one verdict
# ---------------------------------------------------------------------------

def build_verdict(call_id, findings, review_reasons):
    findings = sorted(findings, key=lambda f: (f.turn_index if f.turn_index is not None else -1,
                                               f.rule_id, f.message))
    if findings:
        status = STATUS_VIOLATION
        max_severity = max((f.severity for f in findings), key=lambda s: SEVERITY_ORDER[s])
    elif review_reasons:
        status = STATUS_REVIEW
        max_severity = None
    else:
        status = STATUS_PASS
        max_severity = None
    return Verdict(call_id=call_id, status=status, max_severity=max_severity,
                   findings=findings, review_reasons=list(review_reasons))


def audit_call(call, context, batch_findings=(), rules=PER_CALL_RULES, tone_scores=None):
    started = time.perf_counter()
    stats = CallStats()
    findings = list(batch_findings)
    review_reasons = []

    for rule in rules:
        try:
            findings.extend(rule(call, context.policy))
        except Exception as error:
            review_reasons.append(f"rule {rule.__name__} failed ({type(error).__name__}); "
                                  f"call not fully checked")

    try:
        tone_findings, tone_reasons = assess_tone(call, context, stats, tone_scores)
        findings.extend(tone_findings)
        review_reasons.extend(tone_reasons)
    except Exception as error:
        review_reasons.append(f"tone check failed ({type(error).__name__}); V8 not checked")

    verdict = build_verdict(call.call_id, findings, review_reasons)
    stats.latency_ms = (time.perf_counter() - started) * 1000
    return verdict, stats


# ---------------------------------------------------------------------------
# Batch driver (sequential or multi-process)
# ---------------------------------------------------------------------------

_WORKER_CONTEXT = None
CHUNK_SIZE = 256


def _init_worker(context):
    global _WORKER_CONTEXT
    _WORKER_CONTEXT = context


def _score_chunk(calls, context):
    """One model call for every agent utterance in the chunk.

    scikit-learn has a fixed overhead per predict call, so scoring 256
    calls at once is several times faster than scoring them one by one.
    Returns a list of per-call score lists, or None if scoring failed
    (each call then retries on its own and fails closed if needed).
    """
    if context.tone_model is None:
        return None
    texts, owners = [], []
    for position, call in enumerate(calls):
        for turn in call.turns:
            if turn.speaker == "agent":
                texts.append(turn.text)
                owners.append(position)
    if not texts:
        return [[] for _ in calls]
    try:
        scores = context.tone_model.predict_proba(texts)
    except Exception:
        return None
    per_call = [[] for _ in calls]
    for owner, score in zip(owners, scores):
        per_call[owner].append(float(score))
    return per_call


def _audit_chunk(items):
    context = _WORKER_CONTEXT
    calls = [call for call, _, _ in items]
    scoring_started = time.perf_counter()
    chunk_scores = _score_chunk(calls, context)
    scoring_share_ms = (time.perf_counter() - scoring_started) * 1000 / max(1, len(calls))
    outputs = []
    for position, (call, batch_findings, batch_reasons) in enumerate(items):
        scores = chunk_scores[position] if chunk_scores is not None else None
        verdict, stats = audit_call(call, context, batch_findings, tone_scores=scores)
        # Batched scoring time is shared out evenly so per-call latency stays honest.
        stats.latency_ms += scoring_share_ms
        if batch_reasons:
            verdict = build_verdict(verdict.call_id, verdict.findings,
                                    verdict.review_reasons + batch_reasons)
        outputs.append((verdict, stats))
    return outputs


def audit_batch(lines, context, workers=1, history=None):
    """Audit a batch of JSON lines.

    history: calls audited in earlier batches (used by watch mode). They are
    only used for the V2 daily call count and duplicate detection; they do
    not get new verdicts.
    """
    history = list(history or [])
    result = AuditResult()
    records, quarantined, non_empty = parse_records(
        lines, known_ids={call.call_id for call in history})
    result.quarantined = quarantined
    result.records = records
    result.input_lines = non_empty

    try:
        frequency_findings = check_call_frequency(history + records, context.policy)
        frequency_reason = []
    except Exception as error:
        frequency_findings = {}
        frequency_reason = [f"frequency check failed ({type(error).__name__}); V2 not checked"]

    items = [(call, frequency_findings.get(call.call_id, []), frequency_reason)
             for call in records]

    chunks = [items[i:i + CHUNK_SIZE] for i in range(0, len(items), CHUNK_SIZE)]
    if workers <= 1 or len(chunks) < 2:
        _init_worker(context)
        chunk_outputs = [_audit_chunk(chunk) for chunk in chunks]
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                 initargs=(context,)) as pool:
            chunk_outputs = list(pool.map(_audit_chunk, chunks))
    outputs = [output for chunk in chunk_outputs for output in chunk]

    result.verdicts = [verdict for verdict, _ in outputs]
    result.stats = [stats for _, stats in outputs]

    # Runtime self-check of the completeness invariant.
    audited_ids = [v.call_id for v in result.verdicts]
    if len(audited_ids) != len(set(audited_ids)):
        raise RuntimeError("invariant broken: a call received more than one verdict")
    if len(result.verdicts) + len(result.quarantined) != non_empty:
        raise RuntimeError("invariant broken: input lines and outputs do not add up")
    return result
