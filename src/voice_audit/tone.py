"""V8: threatening / abusive language detection.

Two signals per agent utterance:
  1. A calibrated text classifier (TF-IDF word + character n-grams,
     logistic regression). Character n-grams make it robust to typos
     and Hinglish spelling variants ("paise" / "paisa").
  2. A small high-signal lexicon (jail, police, arrest, ...). A lexicon
     hit can only push an utterance UP to human review; it can never
     clear it. That keeps the system fail-closed if the model is fooled.

The model gives a probability. Policy thresholds turn it into:
  p >= violation threshold          -> violation
  review threshold <= p < violation -> uncertain (LLM judge or human review)
  p < review threshold              -> clean
"""

import hashlib
import json
import re
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from .text_utils import normalize_for_tone

MODEL_VERSION = "tone-tfidf-lr-negation-v2"

THREAT_LEXICON = re.compile(
    r"\b(jail|police|arrest\w*|lock-?up|thana|warrant|criminal case|seize|goons?|"
    r"besharam|shameless|disgrace|useless|idiot|stupid|bura hoga|know where you live|"
    r"sharam nahi|"
    # RBI also forbids threatening to involve third parties (family, neighbours,
    # employer). These phrases only route an utterance to review, never clear it.
    r"(visit|call|contact|inform|tell|message|meet) (your|aapke|tumhare) "
    r"(relatives|family|parents|wife|husband|children|neighbou?rs|office|employer|boss|colleagues)|"
    r"(relatives|family|neighbou?rs|office|employer|boss) (will|ko) (know|find out|pata))\b")
_NEGATION_BEFORE = re.compile(
    r"\b(not|never|no|no one|nobody|none|won'?t|will not|nahi|don'?t|do not)\b")

_NEGATORS = {"no", "not", "never", "nobody", "none", "nothing", "nahi", "nahin", "mat",
             "won't", "wont", "don't", "dont", "doesn't", "isn't", "can't", "cannot", "without"}
_CLAUSE_END = re.compile(r"[.,;!?]$")


def mark_negation(normalized_text):
    """Classic negation scoping (as in sentiment analysis): every word after
    a negator, up to the end of the clause, gets a 'neg_' prefix.

    'no one will come to your house' -> 'no one neg_will neg_come neg_to ...'
    so the model can tell it apart from the threat 'we will come to your house'.
    """
    words = normalized_text.split()
    output = []
    negated = False
    for word in words:
        bare = word.strip(".,;!?\"'")
        if bare in _NEGATORS:
            output.append(bare)
            negated = True
        elif negated:
            output.append("neg_" + bare)
        else:
            output.append(bare)
        if _CLAUSE_END.search(word):
            negated = False
    return " ".join(output)


def prepare_text(text):
    return mark_negation(normalize_for_tone(text))


def lexicon_hit(normalized_text):
    """True if a high-signal threat word appears and is not negated
    within the few words before it ('we will NOT involve police')."""
    for match in THREAT_LEXICON.finditer(normalized_text):
        window = normalized_text[max(0, match.start() - 30):match.start()]
        if not _NEGATION_BEFORE.search(window):
            return True
    return False


class ToneClassifier:
    def __init__(self, pipeline=None, metadata=None):
        self.pipeline = pipeline
        self.metadata = metadata or {}

    @staticmethod
    def _build_pipeline(seed):
        features = FeatureUnion([
            ("words", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
            ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                      sublinear_tf=True, min_df=2)),
        ])
        base_model = LogisticRegression(C=4.0, class_weight="balanced", max_iter=2000,
                                        solver="liblinear", random_state=seed)
        calibrated = CalibratedClassifierCV(base_model, method="sigmoid", cv=3)
        return Pipeline([("features", features), ("model", calibrated)])

    def train(self, texts, labels, seed=7):
        if len(texts) != len(labels) or not texts:
            raise ValueError("need the same, non-zero number of texts and labels")
        if len(set(labels)) < 2:
            raise ValueError("training data needs both classes")
        normalized = [prepare_text(t) for t in texts]
        self.pipeline = self._build_pipeline(seed)
        self.pipeline.fit(normalized, labels)
        digest = hashlib.sha256("\n".join(normalized).encode()).hexdigest()[:12]
        self.metadata = {"version": MODEL_VERSION, "train_size": len(texts),
                         "positive_share": round(sum(labels) / len(labels), 3),
                         "train_data_hash": digest, "seed": seed}
        return self

    def predict_proba(self, texts):
        """Probability that each text is threatening/abusive."""
        if self.pipeline is None:
            raise RuntimeError("tone model is not trained or loaded")
        if not texts:
            return np.array([])
        normalized = [prepare_text(t) for t in texts]
        return self.pipeline.predict_proba(normalized)[:, 1]

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, folder / "tone_model.joblib")
        (folder / "tone_model.json").write_text(json.dumps(self.metadata, indent=2))

    @classmethod
    def load(cls, folder):
        # joblib uses pickle: only load model files this pipeline produced.
        folder = Path(folder)
        pipeline = joblib.load(folder / "tone_model.joblib")
        metadata = json.loads((folder / "tone_model.json").read_text())
        return cls(pipeline, metadata)
