"""Policy thresholds, loaded from config/policy.json.

Thresholds live in config so compliance can tighten a rule
(for example, the daily call limit) without a code change.
"""

import json
from dataclasses import dataclass
from datetime import time
from pathlib import Path

DEFAULT_POLICY_PATH = Path(__file__).resolve().parents[2] / "config" / "policy.json"


@dataclass
class Policy:
    calling_window_start: time = time(8, 0)
    calling_window_end: time = time(19, 0)
    max_calls_per_borrower_per_day: int = 3
    disclosure_agent_turns: int = 2
    tone_violation_threshold: float = 0.80
    tone_review_threshold: float = 0.35
    llm_min_confidence: float = 0.75
    llm_timeout_seconds: float = 10.0

    def validate(self):
        if self.calling_window_start >= self.calling_window_end:
            raise ValueError("calling window start must be before end")
        if self.max_calls_per_borrower_per_day < 1:
            raise ValueError("max calls per day must be at least 1")
        if self.disclosure_agent_turns < 1:
            raise ValueError("disclosure window must cover at least one agent turn")
        if not (0.0 <= self.tone_review_threshold < self.tone_violation_threshold <= 1.0):
            raise ValueError("need 0 <= review threshold < violation threshold <= 1")
        return self


def _parse_time(text):
    hours, minutes = text.split(":")
    return time(int(hours), int(minutes))


def load_policy(path=None):
    path = Path(path) if path else DEFAULT_POLICY_PATH
    if not path.exists():
        return Policy().validate()
    raw = json.loads(path.read_text())
    policy = Policy(
        calling_window_start=_parse_time(raw.get("calling_window_start", "08:00")),
        calling_window_end=_parse_time(raw.get("calling_window_end", "19:00")),
        max_calls_per_borrower_per_day=int(raw.get("max_calls_per_borrower_per_day", 3)),
        disclosure_agent_turns=int(raw.get("disclosure_agent_turns", 2)),
        tone_violation_threshold=float(raw.get("tone_violation_threshold", 0.80)),
        tone_review_threshold=float(raw.get("tone_review_threshold", 0.35)),
        llm_min_confidence=float(raw.get("llm_min_confidence", 0.75)),
        llm_timeout_seconds=float(raw.get("llm_timeout_seconds", 10)),
    )
    return policy.validate()
