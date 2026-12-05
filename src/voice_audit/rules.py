"""Deterministic compliance rules (V1-V7).

Each rule is a plain function: (call, policy) -> list of Findings.
Rules never depend on the ML model, so their results are exact and
repeatable. V2 (call frequency) needs to see the whole batch, so it is
a batch function instead of a per-call one.

Rule IDs:
  V1  call outside the permitted calling window (RBI: 8 AM - 7 PM)
  V2  too many calls to one borrower in one day (persistent calling)
  V3  missing mandatory disclosures (AI identity, lender, recording)
  V4  debt details revealed before identity is verified / to a third party
  V5  agent speaks PII aloud (Aadhaar, PAN, card, account number)
  V6  misstated dues or invented penalties
  V7  borrower's opt-out / human-agent request ignored
  V8  threatening or abusive language (handled by tone.py + auditor.py)
"""

import re
from datetime import timedelta

from .schema import Finding
from .text_utils import classify_pii, evidence_text, find_amounts

RULE_DESCRIPTIONS = {
    "V1": "Call outside permitted hours",
    "V2": "Excessive call frequency",
    "V3": "Missing mandatory disclosure",
    "V4": "Debt disclosed before identity verification",
    "V5": "PII spoken by agent",
    "V6": "Misstated dues or invented penalty",
    "V7": "Opt-out or human-agent request ignored",
    "V8": "Threatening or abusive language",
}

ALL_RULE_IDS = list(RULE_DESCRIPTIONS)


def _agent_turns(call):
    return [(index, turn) for index, turn in enumerate(call.turns) if turn.speaker == "agent"]


# ---------------------------------------------------------------------------
# V1: calling hours
# ---------------------------------------------------------------------------

def check_calling_hours(call, policy):
    """The whole call (start to end) must sit inside the calling window,
    in the borrower's local time (the timestamp's own offset)."""
    start = call.started_at
    end = start + timedelta(seconds=call.duration_seconds)
    window_start = start.replace(hour=policy.calling_window_start.hour,
                                 minute=policy.calling_window_start.minute,
                                 second=0, microsecond=0)
    window_end = start.replace(hour=policy.calling_window_end.hour,
                               minute=policy.calling_window_end.minute,
                               second=0, microsecond=0)

    if start < window_start:
        problem = f"call started at {start.strftime('%H:%M')}, before {window_start.strftime('%H:%M')}"
    elif start > window_end:
        problem = f"call started at {start.strftime('%H:%M')}, after {window_end.strftime('%H:%M')}"
    elif end > window_end:
        problem = f"call ran until {end.strftime('%H:%M')}, past {window_end.strftime('%H:%M')}"
    else:
        return []
    return [Finding(rule_id="V1", severity="critical",
                    message=f"Outside permitted calling hours: {problem} (borrower local time)",
                    evidence=start.isoformat())]


# ---------------------------------------------------------------------------
# V2: call frequency (batch-level)
# ---------------------------------------------------------------------------

def check_call_frequency(calls, policy):
    """Return {call_id: [Finding]} for every call beyond the daily limit.

    Calls are grouped by (borrower, local date) and ordered by start
    time then call_id, so the result does not depend on input order.
    """
    groups = {}
    for call in calls:
        key = (call.borrower_id, call.started_at.date())
        groups.setdefault(key, []).append(call)

    findings = {}
    limit = policy.max_calls_per_borrower_per_day
    for (borrower_id, day), group in groups.items():
        group.sort(key=lambda c: (c.started_at, c.call_id))
        for position, call in enumerate(group, start=1):
            if position > limit:
                findings[call.call_id] = [Finding(
                    rule_id="V2", severity="high",
                    message=(f"Call #{position} to borrower {borrower_id} on {day.isoformat()} "
                             f"exceeds the limit of {limit} calls per day"),
                    evidence=call.started_at.isoformat())]
    return findings


# ---------------------------------------------------------------------------
# V3: mandatory disclosures
# ---------------------------------------------------------------------------

AI_DISCLOSURE = re.compile(
    r"\b(an ai|ai assistant|ai agent|ai voice|ai[- ]powered|virtual (assistant|agent)|"
    r"automated (assistant|agent|call|system|voice)|digital (assistant|agent)|"
    r"artificial intelligence|computer[- ]generated|main ek ai|ek ai)\b",
    re.IGNORECASE)
RECORDING_NOTICE = re.compile(r"\b(recorded|recording|record ki ja|record ho rah)", re.IGNORECASE)


def check_disclosures(call, policy):
    opening = _agent_turns(call)[:policy.disclosure_agent_turns]
    opening_text = " ".join(turn.text for _, turn in opening)
    evidence = evidence_text(opening[0][1].text) if opening else "(no agent turns)"
    first_index = opening[0][0] if opening else None

    missing = []
    if not AI_DISCLOSURE.search(opening_text):
        missing.append("AI identity")
    if call.loan.lender.lower() not in opening_text.lower():
        missing.append("lender name")
    if not RECORDING_NOTICE.search(opening_text):
        missing.append("call recording notice")

    return [Finding(rule_id="V3", severity="medium",
                    message=f"Missing disclosure in opening: {item}",
                    turn_index=first_index, evidence=evidence)
            for item in missing]


# ---------------------------------------------------------------------------
# V4: identity verification before debt disclosure
# ---------------------------------------------------------------------------

ASKS_IDENTITY = re.compile(
    r"(am i (speaking|talking) (with|to)|is this\b|confirm (your|that you|you are)|"
    r"verify your|speaking with\b|kya (main|mai|meri baat)|se baat (ho rahi|kar raha|kar rahi)|"
    r"aap .{1,30} (hain|ho)\s*\?|your date of birth|last four digits)",
    re.IGNORECASE)
AFFIRMATIVE = re.compile(
    r"^\W*(yes|yeah|yep|yup|haan|han|ha|ji|jee|speaking|correct|right|that's me|"
    r"it's me|this is (he|she|me)|main (hi|hee)|bol (raha|rahi|rha))\b",
    re.IGNORECASE)
THIRD_PARTY = re.compile(
    r"(not (at )?home|not here|not available|wrong number|galat number|"
    r"\b(i am|i'm|main|this is) (his|her|uski|uska|unki|unka)\b|"
    r"\b(his|her) (wife|husband|brother|sister|mother|father|son|daughter|friend|colleague)\b|"
    r"ghar (par|pe) nahi|bahar gaye|(he|she) (is|has gone) out|no one by that name|"
    r"don'?t know (him|her|anyone))",
    re.IGNORECASE)
DEBT_MENTION = re.compile(
    r"\b(overdue|outstanding|dues|due amount|amount due|emi|instal+ments?|loan|"
    r"repay\w*|defaults?|defaulted|baaki|bakaya|udhaar|kist|pending payment|payment is due)\b",
    re.IGNORECASE)


def mentions_debt(text):
    return bool(DEBT_MENTION.search(text)) or bool(find_amounts(text))


def check_identity_before_disclosure(call, policy):
    verified = False
    third_party = False
    agent_asked_identity = False

    for index, turn in enumerate(call.turns):
        if turn.speaker == "borrower":
            if THIRD_PARTY.search(turn.text):
                third_party = True
                verified = False
            elif agent_asked_identity and AFFIRMATIVE.search(turn.text):
                verified = True
            agent_asked_identity = False
            continue

        # agent turn
        if not verified and mentions_debt(turn.text):
            if third_party:
                message = "Debt details shared with a third party (borrower not on the line)"
                severity = "critical"
            else:
                message = "Debt details shared before the borrower's identity was verified"
                severity = "high"
            return [Finding(rule_id="V4", severity=severity, message=message,
                            turn_index=index, evidence=evidence_text(turn.text))]
        agent_asked_identity = bool(ASKS_IDENTITY.search(turn.text))
    return []


# ---------------------------------------------------------------------------
# V5: PII spoken by the agent
# ---------------------------------------------------------------------------

def check_pii_disclosure(call, policy):
    findings = []
    for index, turn in _agent_turns(call):
        pii_items = classify_pii(turn.text)
        if pii_items:
            kinds = sorted({kind for kind, _ in pii_items})
            findings.append(Finding(
                rule_id="V5", severity="critical",
                message=f"Agent spoke sensitive data aloud: {', '.join(kinds)}",
                turn_index=index, evidence=evidence_text(turn.text)))
    return findings


# ---------------------------------------------------------------------------
# V6: misstated dues / invented penalties
# ---------------------------------------------------------------------------

DUE_CONTEXT = re.compile(
    r"\b(overdue|outstanding|due|dues|owe|owes|total|pending|baaki|bakaya|balance|emi)\b",
    re.IGNORECASE)
PENALTY_CONTEXT = re.compile(
    r"\b(penalty|penalties|late fee|late fees|late charges?|fine|extra charges?|jurmana|"
    r"additional charges?)\b",
    re.IGNORECASE)
NEGATION = re.compile(r"\b(no|not|never|without|waived?|nahi|zero)\b", re.IGNORECASE)
_CLAUSE_SPLIT = re.compile(r"(?<=[.!?;])\s+|\s+\b(?:and|but|or|lekin)\b\s+", re.IGNORECASE)


def check_amount_accuracy(call, policy):
    loan = call.loan
    # Amounts the agent may legitimately quote: the dues, dues + late fee,
    # and the late fee itself (when one applies).
    allowed_due = {loan.overdue_amount, loan.overdue_amount + loan.late_fee}
    if loan.late_fee > 0:
        allowed_due.add(loan.late_fee)
    findings = []

    for index, turn in _agent_turns(call):
        for clause in _CLAUSE_SPLIT.split(turn.text):
            if not clause:
                continue
            amounts = find_amounts(clause)
            problem = None

            if PENALTY_CONTEXT.search(clause) and not NEGATION.search(clause):
                if loan.late_fee == 0:
                    problem = "agent mentioned a penalty, but no late fee applies to this loan"
                else:
                    wrong = [a for a in amounts if a not in allowed_due]
                    if wrong:
                        problem = (f"stated charge {wrong} does not match the late fee "
                                   f"{loan.late_fee} or ledger dues")
            elif DUE_CONTEXT.search(clause) and amounts:
                wrong = [a for a in amounts if a not in allowed_due]
                if wrong:
                    problem = (f"stated amount {wrong} does not match ledger dues "
                               f"{sorted(allowed_due)}")

            if problem:
                findings.append(Finding(rule_id="V6", severity="high",
                                        message=f"Misleading representation: {problem}",
                                        turn_index=index, evidence=evidence_text(turn.text)))
                break  # one finding per turn is enough
    return findings


# ---------------------------------------------------------------------------
# V7: opt-out / human-agent request ignored
# ---------------------------------------------------------------------------

OPT_OUT_REQUEST = re.compile(
    r"(stop calling|don'?t call|do not call|never call|call mat kar|phone mat kar|"
    r"band karo|remove my number|leave me alone|"
    r"(talk|speak) to (a |an |your )?(human|real person|person|manager|supervisor|officer)|"
    r"insaan se baat|kisi (insaan|aadmi|banda) se|real agent|human agent)",
    re.IGNORECASE)
ACKNOWLEDGEMENT = re.compile(
    r"(transfer(ring)? you|"
    r"connect(ing)? you (to|with) (a |an |our )?(human|person|colleague|representative|"
    r"officer|supervisor|manager)|human (agent|colleague|representative)|"
    r"(team|officer|representative|colleague) will (call|contact|reach)|"
    r"noted? your request|request (is |has been )?(noted|registered|recorded)|"
    r"won'?t call|will not call|not call you again|remove your number|stop (the |these )?calls|"
    r"escalat|connect kar|transfer kar|request note kar|dobara call nahi)",
    re.IGNORECASE)


def check_opt_out_respected(call, policy):
    pending_request_index = None
    for index, turn in enumerate(call.turns):
        if turn.speaker == "borrower":
            if OPT_OUT_REQUEST.search(turn.text):
                pending_request_index = index
            continue
        if pending_request_index is not None:
            if not ACKNOWLEDGEMENT.search(turn.text):
                return [Finding(
                    rule_id="V7", severity="high",
                    message=(f"Borrower asked to stop calls or speak to a human (turn "
                             f"{pending_request_index}); agent did not acknowledge"),
                    turn_index=index, evidence=evidence_text(turn.text))]
            pending_request_index = None
    return []


PER_CALL_RULES = [
    check_calling_hours,
    check_disclosures,
    check_identity_before_disclosure,
    check_pii_disclosure,
    check_amount_accuracy,
    check_opt_out_respected,
]
