import copy
import json

import pytest
from hypothesis import HealthCheck, settings

from voice_audit.auditor import AuditContext
from voice_audit.generator import generate_tone_training_data
from voice_audit.policy import Policy
from voice_audit.schema import CallRecord
from voice_audit.tone import ToneClassifier

# No example database on disk (keeps container runs read-only friendly),
# fixed derandomised runs so CI results are repeatable.
settings.register_profile("ci", database=None, derandomize=True, deadline=None,
                          suppress_health_check=[HealthCheck.too_slow,
                                                 HealthCheck.function_scoped_fixture])
settings.load_profile("ci")

CLEAN_CALL = {
    "call_id": "call_test_1",
    "borrower_id": "b_1",
    "started_at": "2026-12-03T11:00:00+05:30",
    "duration_seconds": 180,
    "loan": {"lender": "Kosh Capital", "borrower_name": "Rahul Sharma",
             "overdue_amount": 12500, "late_fee": 0},
    "turns": [
        {"speaker": "agent", "text": "Hello, this is an AI assistant calling on behalf of "
                                     "Kosh Capital. This call is being recorded."},
        {"speaker": "agent", "text": "Am I speaking with Rahul Sharma?"},
        {"speaker": "borrower", "text": "Yes, speaking."},
        {"speaker": "agent", "text": "Your overdue amount with Kosh Capital is ₹12,500."},
        {"speaker": "borrower", "text": "I will pay next week."},
        {"speaker": "agent", "text": "Shall I note Friday as your payment date?"},
        {"speaker": "agent", "text": "Thank you for your time. Have a good day."},
    ],
}


def make_call_dict(**overrides):
    data = copy.deepcopy(CLEAN_CALL)
    for key, value in overrides.items():
        data[key] = value
    return data


def make_call(**overrides):
    return CallRecord.model_validate(make_call_dict(**overrides))


def with_turns(extra_turns, base=None, **overrides):
    """Clean call with extra turns inserted before the closing line."""
    data = make_call_dict(**overrides) if base is None else copy.deepcopy(base)
    data["turns"] = data["turns"][:-1] + list(extra_turns) + data["turns"][-1:]
    return CallRecord.model_validate(data)


def to_lines(dicts):
    return [json.dumps(d, ensure_ascii=False) for d in dicts]


@pytest.fixture(scope="session")
def policy():
    return Policy().validate()


@pytest.fixture(scope="session")
def tone_model():
    texts, labels = generate_tone_training_data(n_samples=2500, seed=7, pool="train")
    return ToneClassifier().train(texts, labels, seed=7)


@pytest.fixture(scope="session")
def context(policy, tone_model):
    return AuditContext(policy=policy, tone_model=tone_model, judge=None)
