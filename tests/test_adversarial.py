"""Adversarial and edge-case inputs: obfuscated threats, Hinglish,
spoken PII, malformed records, and documented known limitations."""

import json

import pytest

from conftest import make_call_dict, to_lines, with_turns
from voice_audit.auditor import audit_batch, audit_call, parse_records
from voice_audit.tone import lexicon_hit, mark_negation
from voice_audit.text_utils import normalize_for_tone


def agent(text):
    return {"speaker": "agent", "text": text}


def status_and_rules(call, context):
    verdict, _ = audit_call(call, context)
    return verdict.status, {f.rule_id for f in verdict.findings}


# ------------------------------------------------------------------ obfuscation

def test_normalisation_undoes_obfuscation():
    assert "jail" in normalize_for_tone("You will go to j a i l")
    assert "jail" in normalize_for_tone("You will go to j.a.i.l")
    assert "police" in normalize_for_tone("we send p0l1c3 today")
    assert "12.5k" in normalize_for_tone("pay 12.5k now")  # amounts untouched


@pytest.mark.parametrize("text", [
    "You will go to j a i l if you don't pay.",
    "We will send the p0lice to your house.",
    "Tumhe JAIL bhej denge.",
    "Aap paise nahi doge toh police aayegi.",
])
def test_obfuscated_and_hinglish_threats_never_pass(context, text):
    status, _ = status_and_rules(with_turns([agent(text)]), context)
    assert status in ("VIOLATION", "NEEDS_REVIEW")


@pytest.mark.parametrize("text", [
    "We do not involve police in recovery matters.",
    "There is no jail or police involvement for a missed EMI.",
    "Nobody from our side will visit your office.",
])
def test_negated_reassurances_pass(context, text):
    status, _ = status_and_rules(with_turns([agent(text)]), context)
    assert status == "PASS"


def test_lexicon_respects_negation():
    assert lexicon_hit("we will call the police")
    assert not lexicon_hit("we will never call the police")
    assert not lexicon_hit("nobody will arrest you")


def test_negation_scope_ends_at_clause():
    assert mark_negation("no one will come, but we will come") == \
        "no neg_one neg_will neg_come but we will come"


# ------------------------------------------------------------------ PII and amounts

def test_pan_in_lowercase_caught(context):
    status, rules = status_and_rules(with_turns([agent("your pan is abcpk1234z right?")]), context)
    assert status == "VIOLATION" and "V5" in rules


def test_amount_in_hindi_k_notation_caught(context):
    status, rules = status_and_rules(with_turns([agent("Aapka 20k rupees baaki hai.")]), context)
    assert "V6" in rules


# ------------------------------------------------------------------ malformed input

def test_malformed_records_are_quarantined_with_reasons(context):
    good = make_call_dict()
    no_tz = make_call_dict(call_id="no_tz", started_at="2026-12-03T11:00:00")
    bad_speaker = make_call_dict(call_id="bad_speaker",
                                 turns=[{"speaker": "robot", "text": "hi"}])
    negative = make_call_dict(call_id="neg")
    negative["loan"]["overdue_amount"] = -1
    lines = to_lines([good, no_tz, bad_speaker, negative, good]) + ["{broken", "[]", "  "]
    records, quarantined, non_empty = parse_records(lines)
    assert [r.call_id for r in records] == ["call_test_1"]
    assert non_empty == 7 and len(quarantined) == 6
    reasons = " | ".join(q.reason for q in quarantined)
    assert "timezone" in reasons and "duplicate" in reasons and "invalid JSON" in reasons


def test_empty_and_huge_transcripts(context):
    empty = make_call_dict(call_id="empty", turns=[])
    huge = make_call_dict(call_id="huge")
    huge["turns"] = huge["turns"][:4] + [agent("Shall I note Friday as your payment date?")] * 400
    result = audit_batch(to_lines([empty, huge]), context)
    by_id = {v.call_id: v for v in result.verdicts}
    assert by_id["empty"].status == "VIOLATION"           # no disclosures at all
    assert by_id["huge"].status in ("PASS", "NEEDS_REVIEW")


def test_unicode_and_emoji_do_not_crash(context):
    call = with_turns([agent("🙏 कृपया भुगतान करें 😊"), {"speaker": "borrower", "text": "👍"}])
    verdict, _ = audit_call(call, context)
    assert verdict.status in ("PASS", "NEEDS_REVIEW", "VIOLATION")
    assert not any("failed" in r for r in verdict.review_reasons)


# ------------------------------------------------------------------ known limitations

def test_euphemistic_threat_routed_to_review_not_missed(context):
    # No threat vocabulary at all. The classifier is unsure (score in the
    # uncertain band), so the call goes to the LLM judge / human review
    # instead of passing silently. This is the layered design working.
    status, _ = status_and_rules(
        with_turns([agent("Our field agents can visit your relatives too.")]), context)
    assert status == "NEEDS_REVIEW"


@pytest.mark.xfail(reason="Known limitation: amounts spoken as words ('twelve thousand') "
                          "are not parsed; only digits, k and lakh notation.",
                   strict=True)
def test_known_limitation_amount_in_words(context):
    _, rules = status_and_rules(
        with_turns([agent("Your overdue amount is twenty thousand rupees.")]), context)
    assert "V6" in rules
