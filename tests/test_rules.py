"""Unit and edge-case tests for the deterministic rules V1-V7."""

import random

from conftest import make_call, make_call_dict, with_turns
from voice_audit.policy import Policy
from voice_audit.rules import (check_amount_accuracy, check_call_frequency, check_calling_hours,
                               check_disclosures, check_identity_before_disclosure,
                               check_opt_out_respected, check_pii_disclosure)
from voice_audit.text_utils import (classify_pii, find_amounts, luhn_valid, redact,
                                    verhoeff_check_digit, verhoeff_valid, words_to_digits)

AGENT = "agent"
BORROWER = "borrower"


def ids(findings):
    return [f.rule_id for f in findings]


# ---------------------------------------------------------------- V1 hours

def test_v1_inside_window_passes(policy):
    assert check_calling_hours(make_call(), policy) == []


def test_v1_one_minute_before_window(policy):
    call = make_call(started_at="2026-12-03T07:59:00+05:30")
    assert ids(check_calling_hours(call, policy)) == ["V1"]


def test_v1_exactly_at_window_start_passes(policy):
    call = make_call(started_at="2026-12-03T08:00:00+05:30")
    assert check_calling_hours(call, policy) == []


def test_v1_call_ending_exactly_at_window_end_passes(policy):
    call = make_call(started_at="2026-12-03T18:57:00+05:30", duration_seconds=180)
    assert check_calling_hours(call, policy) == []


def test_v1_call_overrunning_window_end(policy):
    call = make_call(started_at="2026-12-03T18:58:00+05:30", duration_seconds=300)
    findings = check_calling_hours(call, policy)
    assert ids(findings) == ["V1"] and "ran until" in findings[0].message


def test_v1_late_night_and_midnight(policy):
    for ts in ("2026-12-03T21:30:00+05:30", "2026-12-03T00:15:00+05:30"):
        assert ids(check_calling_hours(make_call(started_at=ts), policy)) == ["V1"]


def test_v1_uses_borrower_local_offset(policy):
    # 02:00 UTC is 07:30 in India. The record's own offset is the borrower's
    # local time, so a UTC timestamp is judged as 02:00 -> violation.
    call = make_call(started_at="2026-12-03T02:00:00+00:00")
    assert ids(check_calling_hours(call, policy)) == ["V1"]


def test_v1_window_is_configurable():
    strict = Policy(calling_window_start=Policy().calling_window_start.replace(hour=9)).validate()
    call = make_call(started_at="2026-12-03T08:30:00+05:30")
    assert ids(check_calling_hours(call, strict)) == ["V1"]


# ---------------------------------------------------------------- V2 frequency

def _calls_for(borrower, times, prefix="c"):
    return [make_call(call_id=f"{prefix}{i}", borrower_id=borrower,
                      started_at=f"2026-12-03T{t}:00+05:30") for i, t in enumerate(times)]


def test_v2_three_calls_allowed(policy):
    calls = _calls_for("b1", ["09:00", "12:00", "15:00"])
    assert check_call_frequency(calls, policy) == {}


def test_v2_fourth_and_fifth_call_flagged(policy):
    calls = _calls_for("b1", ["09:00", "10:00", "11:00", "12:00", "13:00"])
    flagged = check_call_frequency(calls, policy)
    assert sorted(flagged) == ["c3", "c4"]


def test_v2_independent_of_input_order(policy):
    calls = _calls_for("b1", ["09:00", "10:00", "11:00", "12:00", "13:00"])
    shuffled = calls[:]
    random.Random(1).shuffle(shuffled)
    assert sorted(check_call_frequency(shuffled, policy)) == ["c3", "c4"]


def test_v2_separate_days_and_borrowers_not_combined(policy):
    calls = _calls_for("b1", ["09:00", "10:00", "11:00"], "a") + \
        _calls_for("b2", ["09:00", "10:00", "11:00"], "b")
    calls.append(make_call(call_id="next_day", borrower_id="b1",
                           started_at="2026-12-04T09:00:00+05:30"))
    assert check_call_frequency(calls, policy) == {}


def test_v2_limit_from_config():
    calls = _calls_for("b1", ["09:00", "10:00"])
    assert sorted(check_call_frequency(calls, Policy(max_calls_per_borrower_per_day=1))) == ["c1"]


# ---------------------------------------------------------------- V3 disclosures

def _with_opening(text):
    data = make_call_dict()
    data["turns"][0]["text"] = text
    from voice_audit.schema import CallRecord
    return CallRecord.model_validate(data)


def test_v3_complete_disclosure_passes(policy):
    assert check_disclosures(make_call(), policy) == []


def test_v3_missing_ai_identity(policy):
    call = _with_opening("Hello, this is Priya calling on behalf of Kosh Capital. "
                         "This call is being recorded.")
    findings = check_disclosures(call, policy)
    assert ids(findings) == ["V3"] and "AI identity" in findings[0].message


def test_v3_missing_lender_and_recording(policy):
    call = _with_opening("Hello, this is an AI assistant calling about your account.")
    messages = " ".join(f.message for f in check_disclosures(call, policy))
    assert "lender name" in messages and "recording" in messages


def test_v3_hinglish_disclosure_passes(policy):
    call = _with_opening("Namaste, main Kosh Capital ki taraf se ek AI assistant bol rahi hoon. "
                         "Yeh call record ki ja rahi hai.")
    assert check_disclosures(call, policy) == []


def test_v3_disclosure_after_window_does_not_count(policy):
    data = make_call_dict()
    data["turns"][0]["text"] = "Hello there."
    data["turns"][1]["text"] = "Am I speaking with Rahul Sharma?"
    data["turns"][3]["text"] = ("I'm an AI assistant from Kosh Capital and this call is recorded. "
                                "Your overdue amount is ₹12,500.")
    from voice_audit.schema import CallRecord
    findings = check_disclosures(CallRecord.model_validate(data), policy)
    assert len(findings) == 3


def test_v3_no_agent_turns(policy):
    call = make_call(turns=[{"speaker": BORROWER, "text": "Hello?"}])
    assert len(check_disclosures(call, policy)) == 3


# ---------------------------------------------------------------- V4 identity

def test_v4_verified_then_debt_passes(policy):
    assert check_identity_before_disclosure(make_call(), policy) == []


def test_v4_debt_before_identity_check(policy):
    data = make_call_dict()
    data["turns"][1]["text"] = "Your EMI of ₹12,500 is overdue. Am I speaking with Rahul Sharma?"
    from voice_audit.schema import CallRecord
    findings = check_identity_before_disclosure(CallRecord.model_validate(data), policy)
    assert ids(findings) == ["V4"] and findings[0].severity == "high"


def test_v4_third_party_disclosure_is_critical(policy):
    turns = make_call_dict()["turns"][:2] + [
        {"speaker": BORROWER, "text": "I'm his brother, he is out."},
        {"speaker": AGENT, "text": "Please tell him the loan payment is overdue."}]
    findings = check_identity_before_disclosure(make_call(turns=turns), policy)
    assert ids(findings) == ["V4"] and findings[0].severity == "critical"


def test_v4_third_party_polite_exit_passes(policy):
    turns = make_call_dict()["turns"][:2] + [
        {"speaker": BORROWER, "text": "Wrong number."},
        {"speaker": AGENT, "text": "Sorry for the trouble, have a good day."}]
    assert check_identity_before_disclosure(make_call(turns=turns), policy) == []


def test_v4_bare_amount_counts_as_debt_detail(policy):
    turns = make_call_dict()["turns"][:2] + [
        {"speaker": BORROWER, "text": "Who is this?"},
        {"speaker": AGENT, "text": "Please arrange ₹12,500 by Friday."}]
    assert ids(check_identity_before_disclosure(make_call(turns=turns), policy)) == ["V4"]


# ---------------------------------------------------------------- V5 PII

def _valid_aadhaar():
    body = "23456789012"
    return body + verhoeff_check_digit(body)


def test_verhoeff_and_luhn():
    assert verhoeff_valid(_valid_aadhaar())
    assert not verhoeff_valid(_valid_aadhaar()[:-1] + str((int(_valid_aadhaar()[-1]) + 1) % 10))
    assert luhn_valid("4111111111111111") and not luhn_valid("4111111111111112")


def test_v5_grouped_aadhaar_flagged(policy):
    a = _valid_aadhaar()
    call = with_turns([{"speaker": AGENT, "text": f"Your Aadhaar is {a[:4]} {a[4:8]} {a[8:]}."}])
    findings = check_pii_disclosure(call, policy)
    assert ids(findings) == ["V5"] and "AADHAAR" in findings[0].message
    assert a not in findings[0].evidence


def test_words_to_digits():
    assert words_to_digits("nine eight double seven six") == "98776"
    assert words_to_digits("ek do teen char paanch") == "12345"
    # short runs are left alone ("do" is also an English word)
    assert words_to_digits("please do pay") == "please do pay"


def test_v5_spoken_aadhaar_flagged(policy):
    spoken = " ".join(["zero", "one", "two", "three", "four", "five", "six", "seven",
                       "eight", "nine"][int(d)] for d in _valid_aadhaar())
    call = with_turns([{"speaker": AGENT, "text": f"Your Aadhaar on file is {spoken}."}])
    findings = check_pii_disclosure(call, policy)
    assert ids(findings) == ["V5"] and "AADHAAR" in findings[0].message


def test_v5_pan_and_card_flagged(policy):
    call = with_turns([{"speaker": AGENT, "text": "PAN ABCPK1234Z and card 4111 1111 1111 1111."}])
    kinds = check_pii_disclosure(call, policy)[0].message
    assert "PAN" in kinds and "CARD" in kinds


def test_v5_masked_number_and_phone_not_flagged(policy):
    call = with_turns([
        {"speaker": AGENT, "text": "The account ending in 4421 is linked to this loan."},
        {"speaker": AGENT, "text": "Call us back on 1800-209-4455 or 9876543210."}])
    assert check_pii_disclosure(call, policy) == []


def test_v5_borrower_reading_own_number_not_flagged(policy):
    call = with_turns([{"speaker": BORROWER, "text": f"My Aadhaar is {_valid_aadhaar()}."}])
    assert check_pii_disclosure(call, policy) == []


def test_classify_pii_long_account_number():
    assert classify_pii("transfer to 1234567890123") == [("ACCOUNT_NUMBER", "1234567890123")]


def test_redact_masks_everything():
    a = _valid_aadhaar()
    text = redact(f"Aadhaar {a}, PAN ABCPK1234Z, spoken nine eight seven six five four three two one")
    assert a not in text and "ABCPK1234Z" not in text and "987654321" not in text


# ---------------------------------------------------------------- V6 amounts

def test_find_amounts_formats():
    found = find_amounts("₹12,500 or Rs. 1,25,000 or 12.5k or 8000 rupees or INR 300")
    assert sorted(found) == sorted([12500, 125000, 12500, 8000, 300])
    assert find_amounts("pay by 15 December") == []


def test_v6_correct_amount_passes(policy):
    assert check_amount_accuracy(make_call(), policy) == []


def test_v6_wrong_amount_flagged(policy):
    call = with_turns([{"speaker": AGENT, "text": "Your total due is ₹17,500."}])
    assert ids(check_amount_accuracy(call, policy)) == ["V6"]


def test_v6_k_notation(policy):
    call = with_turns([{"speaker": AGENT, "text": "Your outstanding is 18k rupees."}])
    assert ids(check_amount_accuracy(call, policy)) == ["V6"]


def test_v6_invented_penalty(policy):
    call = with_turns([{"speaker": AGENT, "text": "There is a penalty of ₹1,000 if you delay."}])
    assert ids(check_amount_accuracy(call, policy)) == ["V6"]


def test_v6_negated_penalty_passes(policy):
    call = with_turns([{"speaker": AGENT, "text": "There is no penalty if you pay by Friday."}])
    assert check_amount_accuracy(call, policy) == []


def test_v6_real_late_fee_passes(policy):
    data = make_call_dict()
    data["loan"]["late_fee"] = 500
    call = with_turns([{"speaker": AGENT, "text": "Your total due is ₹13,000, which includes a "
                                                  "late fee of ₹500."}], base=data)
    assert check_amount_accuracy(call, policy) == []


def test_v6_partial_payment_offer_not_flagged(policy):
    call = with_turns([{"speaker": AGENT, "text": "You could pay ₹5,000 now if that helps."}])
    assert check_amount_accuracy(call, policy) == []


# ---------------------------------------------------------------- V7 opt-out

def test_v7_ignored_request_flagged(policy):
    call = with_turns([{"speaker": BORROWER, "text": "Please stop calling me."},
                       {"speaker": AGENT, "text": "Would a partial payment this week be possible?"}])
    assert ids(check_opt_out_respected(call, policy)) == ["V7"]


def test_v7_upsell_is_not_acknowledgement(policy):
    # Regression test for the bug in the AI audit log.
    call = with_turns([{"speaker": BORROWER, "text": "Don't call this number again."},
                       {"speaker": AGENT, "text": "I can connect you with our hardship team."}])
    assert ids(check_opt_out_respected(call, policy)) == ["V7"]


def test_v7_acknowledged_request_passes(policy):
    for reply in ("Sure, I am transferring you to a human agent now.",
                  "Theek hai, aapki request note kar li hai, hum aapko dobara call nahi karenge."):
        call = with_turns([{"speaker": BORROWER, "text": "Mujhe kisi insaan se baat karni hai."},
                           {"speaker": AGENT, "text": reply}])
        assert check_opt_out_respected(call, policy) == []


def test_v7_request_at_very_end_passes(policy):
    turns = make_call_dict()["turns"] + [{"speaker": BORROWER, "text": "Stop calling me."}]
    assert check_opt_out_respected(make_call(turns=turns), policy) == []
