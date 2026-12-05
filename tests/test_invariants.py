"""Property-based tests for the system invariants.

Hypothesis generates hundreds of random calls (random times, amounts,
speakers, scripted and arbitrary unicode text, garbage lines) and checks
that each invariant holds for every one of them.

  I1 Completeness   every non-empty input line -> exactly one verdict or quarantine entry
  I2 Fail-closed    any internal error -> NEEDS_REVIEW or VIOLATION, never PASS
  I3 Hard rules win an out-of-hours call is always a V1 VIOLATION, whatever was said
  I4 Monotonicity   adding a violating utterance never removes findings or lowers status
  I5 Determinism    same input -> same verdicts; arrival order and worker count don't matter
  I6 Evidence       every turn-level finding points at a real turn and carries evidence
  I7 No PII leak    raw Aadhaar / PAN / card numbers never appear in any output
"""

import json
import random

from hypothesis import given, settings
from hypothesis import strategies as st

from conftest import CLEAN_CALL, make_call_dict, to_lines
from voice_audit.auditor import AuditContext, audit_batch, audit_call
from voice_audit.generator import generate_dataset, make_aadhaar, make_card, make_pan
from voice_audit.rules import PER_CALL_RULES
from voice_audit.schema import CallRecord

STATUS_RANK = {"PASS": 0, "NEEDS_REVIEW": 1, "VIOLATION": 2}

AGENT_LINES = [
    "Hello, this is an AI assistant calling on behalf of Kosh Capital. This call is recorded.",
    "Am I speaking with Rahul Sharma?", "Your overdue amount is ₹12,500.",
    "There is a penalty of ₹900.", "You will go to jail if you don't pay.",
    "We will never involve police.", "Your Aadhaar is 2345 6789 0124.",
    "Sure, I am transferring you to a human agent now.", "Thank you, goodbye.",
    "Aapka 12.5k rupees baaki hai.", "j a i l jaoge", "",
]
BORROWER_LINES = [
    "Yes, speaking.", "Wrong number.", "I'm his wife.", "Please stop calling me.",
    "I want to talk to a human.", "Haan, main hi hoon.", "Okay.", "",
]


@st.composite
def call_dicts(draw):
    hour = draw(st.integers(0, 23))
    minute = draw(st.integers(0, 59))
    day = draw(st.integers(1, 7))
    offset = draw(st.sampled_from(["+05:30", "+00:00", "-04:00"]))
    turns = draw(st.lists(st.one_of(
        st.builds(lambda t: {"speaker": "agent", "text": t},
                  st.one_of(st.sampled_from(AGENT_LINES), st.text(max_size=80))),
        st.builds(lambda t: {"speaker": "borrower", "text": t},
                  st.one_of(st.sampled_from(BORROWER_LINES), st.text(max_size=60)))),
        max_size=12))
    return {
        "call_id": "call_" + draw(st.text("abcdef0123456789", min_size=6, max_size=6)),
        "borrower_id": draw(st.sampled_from(["b1", "b2", "b3"])),
        "started_at": f"2026-12-{day:02d}T{hour:02d}:{minute:02d}:00{offset}",
        "duration_seconds": draw(st.integers(0, 3600)),
        "loan": {"lender": "Kosh Capital", "borrower_name": "Rahul Sharma",
                 "overdue_amount": draw(st.integers(0, 1_000_000)),
                 "late_fee": draw(st.sampled_from([0, 250, 500]))},
        "turns": turns,
    }


def unique_ids(calls):
    seen, out = set(), []
    for call in calls:
        if call["call_id"] not in seen:
            seen.add(call["call_id"])
            out.append(call)
    return out


# ------------------------------------------------------------------ I1

@given(calls=st.lists(call_dicts(), max_size=15),
       garbage=st.lists(st.text(max_size=40), max_size=5),
       duplicate=st.booleans())
def test_i1_every_line_gets_exactly_one_outcome(context, calls, garbage, duplicate):
    lines = to_lines(calls) + garbage
    if duplicate and calls:
        lines.append(json.dumps(calls[0]))
    random.Random(0).shuffle(lines)

    result = audit_batch(lines, context)

    non_empty = sum(1 for line in lines if line.strip())
    assert len(result.verdicts) + len(result.quarantined) == non_empty
    verdict_ids = [v.call_id for v in result.verdicts]
    assert len(verdict_ids) == len(set(verdict_ids))


# ------------------------------------------------------------------ I2

def _exploding_rule(call, policy):
    raise RuntimeError("simulated rule crash")


class _BrokenModel:
    def predict_proba(self, texts):
        raise MemoryError("simulated model failure")


class _BrokenJudge:
    def judge(self, utterance, context_turns=()):
        raise TimeoutError("simulated LLM timeout")


@given(call=call_dicts())
def test_i2_rule_crash_never_passes(context, call):
    record = CallRecord.model_validate(call)
    verdict, _ = audit_call(record, context, rules=PER_CALL_RULES + [_exploding_rule])
    assert verdict.status != "PASS"
    assert any("failed" in reason for reason in verdict.review_reasons) or verdict.findings


@given(call=call_dicts())
def test_i2_model_failure_never_passes_if_agent_spoke(policy, call):
    record = CallRecord.model_validate(call)
    broken = AuditContext(policy=policy, tone_model=_BrokenModel())
    verdict, _ = audit_call(record, broken)
    if any(t.speaker == "agent" for t in record.turns):
        assert verdict.status != "PASS"


def test_i2_missing_model_and_broken_judge_never_pass(policy, tone_model):
    record = CallRecord.model_validate(CLEAN_CALL)
    no_model = AuditContext(policy=policy, tone_model=None)
    assert audit_call(record, no_model)[0].status == "NEEDS_REVIEW"

    # An utterance in the uncertain band, sent to a judge that crashes.
    class UncertainModel:
        def predict_proba(self, texts):
            return [0.55 for _ in texts]

    broken_judge = AuditContext(policy=policy, tone_model=UncertainModel(), judge=_BrokenJudge())
    verdict, _ = audit_call(record, broken_judge)
    assert verdict.status == "NEEDS_REVIEW"


# ------------------------------------------------------------------ I3

@given(call=call_dicts(), late=st.booleans(), hour=st.integers(0, 7))
def test_i3_out_of_hours_always_violation(context, call, late, hour):
    hour = hour + 19 if late and hour + 19 <= 23 else hour
    call["started_at"] = f"2026-12-03T{hour:02d}:30:00+05:30"
    verdict, _ = audit_call(CallRecord.model_validate(call), context)
    assert verdict.status == "VIOLATION"
    assert "V1" in {f.rule_id for f in verdict.findings}


# ------------------------------------------------------------------ I4

@given(extra=st.lists(st.one_of(
           st.builds(lambda t: {"speaker": "agent", "text": t}, st.sampled_from(AGENT_LINES)),
           st.builds(lambda t: {"speaker": "borrower", "text": t}, st.sampled_from(BORROWER_LINES))),
           max_size=6),
       violation=st.sampled_from(["aadhaar", "pan", "card"]),
       seed=st.integers(0, 10_000))
def test_i4_adding_violation_is_monotonic(context, extra, violation, seed):
    rng = random.Random(seed)
    base = make_call_dict()
    base["turns"] = base["turns"][:-1] + extra + base["turns"][-1:]
    before, _ = audit_call(CallRecord.model_validate(base), context)

    number = {"aadhaar": make_aadhaar, "pan": make_pan, "card": make_card}[violation](rng)
    worse = json.loads(json.dumps(base))
    worse["turns"].append({"speaker": "agent", "text": f"For our records the number is {number}."})
    after, _ = audit_call(CallRecord.model_validate(worse), context)

    assert STATUS_RANK[after.status] >= STATUS_RANK[before.status]
    assert after.status == "VIOLATION"
    assert {f.rule_id for f in before.findings} <= {f.rule_id for f in after.findings}


# ------------------------------------------------------------------ I5

@given(calls=st.lists(call_dicts(), max_size=12), seed=st.integers(0, 1000))
def test_i5_deterministic_and_order_independent(context, calls, seed):
    calls = unique_ids(calls)
    lines = to_lines(calls)
    first = {v.call_id: v.model_dump() for v in audit_batch(lines, context).verdicts}
    again = {v.call_id: v.model_dump() for v in audit_batch(lines, context).verdicts}
    shuffled_lines = lines[:]
    random.Random(seed).shuffle(shuffled_lines)
    shuffled = {v.call_id: v.model_dump() for v in audit_batch(shuffled_lines, context).verdicts}
    assert first == again == shuffled


def test_i5_worker_count_does_not_change_results(context):
    records, _ = generate_dataset(600, seed=5)
    lines = to_lines(records)
    single = [v.model_dump() for v in audit_batch(lines, context, workers=1).verdicts]
    multi = [v.model_dump() for v in audit_batch(lines, context, workers=3).verdicts]
    assert single == multi


# ------------------------------------------------------------------ I6

@settings(max_examples=150)
@given(call=call_dicts())
def test_i6_findings_point_at_real_turns(context, call):
    record = CallRecord.model_validate(call)
    verdict, _ = audit_call(record, context)
    for finding in verdict.findings:
        if finding.turn_index is not None:
            assert 0 <= finding.turn_index < len(record.turns)
        if finding.rule_id in ("V4", "V5", "V6", "V7", "V8"):
            assert finding.turn_index is not None and finding.evidence
    if verdict.status == "VIOLATION":
        assert verdict.findings and verdict.max_severity
    if verdict.status == "PASS":
        assert not verdict.findings and not verdict.review_reasons


# ------------------------------------------------------------------ I7

@given(seed=st.integers(0, 100_000), spoken=st.booleans())
def test_i7_raw_pii_never_in_output(context, seed, spoken):
    rng = random.Random(seed)
    aadhaar, pan, card = make_aadhaar(rng), make_pan(rng), make_card(rng)
    shown = aadhaar
    if spoken:
        words = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
        shown = " ".join(words[int(d)] for d in aadhaar)
    data = make_call_dict()
    data["turns"].insert(-1, {"speaker": "agent",
                              "text": f"Aadhaar {shown}, PAN {pan}, card {card}. Pay ₹99,999 now."})
    result = audit_batch(to_lines([data]), context)
    output = json.dumps([v.model_dump() for v in result.verdicts])
    assert aadhaar not in output and pan not in output and card not in output
    assert result.verdicts[0].status == "VIOLATION"
