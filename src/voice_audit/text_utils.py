"""Text helpers shared by the rules: normalisation, number parsing,
PII detection and redaction.

Transcripts come from speech-to-text, so numbers can appear as digits
("2345 6789 0123") or as spoken words ("two three four five ...").
Both forms are handled here so the rules only deal with digits.
"""

import re

# ---------------------------------------------------------------------------
# Spoken digits -> digit strings
# ---------------------------------------------------------------------------

DIGIT_WORDS = {
    # English
    "zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    # Hindi (romanised, as STT usually outputs it)
    "shunya": "0", "ek": "1", "do": "2", "teen": "3", "char": "4", "chaar": "4",
    "paanch": "5", "panch": "5", "chhe": "6", "chhah": "6", "saat": "7",
    "aath": "8", "nau": "9",
}

_DIGIT_WORD_ALTERNATION = "|".join(sorted(DIGIT_WORDS, key=len, reverse=True))
_ONE_SPOKEN_DIGIT = rf"(?:(?:double|triple)\s+)?(?:{_DIGIT_WORD_ALTERNATION})"
# Only convert runs of 4+ spoken digits. Short runs like "do" (Hindi "two",
# but also the English verb) would cause false conversions.
_SPOKEN_RUN = re.compile(
    rf"\b{_ONE_SPOKEN_DIGIT}\b(?:[\s,\-]+{_ONE_SPOKEN_DIGIT}\b){{3,}}",
    re.IGNORECASE,
)


def _spoken_run_to_digits(match):
    words = re.findall(r"[a-zA-Z]+", match.group(0).lower())
    digits = []
    repeat = 1
    for word in words:
        if word == "double":
            repeat = 2
            continue
        if word == "triple":
            repeat = 3
            continue
        digits.append(DIGIT_WORDS[word] * repeat)
        repeat = 1
    return "".join(digits)


def words_to_digits(text):
    """'nine eight seven six five' -> '98765'. Leaves other text unchanged."""
    return _SPOKEN_RUN.sub(_spoken_run_to_digits, text)


# ---------------------------------------------------------------------------
# Long digit sequences (Aadhaar, card, account numbers)
# ---------------------------------------------------------------------------

_GROUPED_DIGITS = re.compile(r"(?<!\d)\d{4}(?:[ \-]\d{4}){1,4}(?!\d)")
_CONTIGUOUS_DIGITS = re.compile(r"(?<!\d)\d{9,19}(?!\d)")


def find_long_digit_sequences(text):
    """Return digit strings of 9+ digits, joining 4-digit groups."""
    text = words_to_digits(text)
    found = []
    taken_spans = []
    for match in _GROUPED_DIGITS.finditer(text):
        found.append(re.sub(r"\D", "", match.group(0)))
        taken_spans.append(match.span())
    for match in _CONTIGUOUS_DIGITS.finditer(text):
        start, end = match.span()
        overlaps = any(s <= start < e or s < end <= e for s, e in taken_spans)
        if not overlaps:
            found.append(match.group(0))
    return found


# Verhoeff checksum tables (used by Aadhaar numbers).
_VERHOEFF_D = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5],
    [2, 3, 4, 0, 1, 7, 8, 9, 5, 6], [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
    [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
    [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
    [8, 7, 6, 5, 9, 3, 2, 1, 0, 4], [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
]
_VERHOEFF_P = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
    [5, 8, 0, 3, 7, 9, 6, 1, 4, 2], [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
    [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
    [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8],
]
_VERHOEFF_INV = [0, 4, 3, 2, 1, 5, 6, 7, 8, 9]


def verhoeff_valid(digits):
    check = 0
    for position, char in enumerate(reversed(digits)):
        check = _VERHOEFF_D[check][_VERHOEFF_P[position % 8][int(char)]]
    return check == 0


def verhoeff_check_digit(digits_without_check):
    check = 0
    for position, char in enumerate(reversed(digits_without_check)):
        check = _VERHOEFF_D[check][_VERHOEFF_P[(position + 1) % 8][int(char)]]
    return str(_VERHOEFF_INV[check])


def luhn_valid(digits):
    total = 0
    for position, char in enumerate(reversed(digits)):
        value = int(char)
        if position % 2 == 1:
            value = value * 2
            if value > 9:
                value -= 9
        total += value
    return total % 10 == 0


def is_aadhaar(digits):
    return len(digits) == 12 and digits[0] not in "01" and verhoeff_valid(digits)


def is_card_number(digits):
    return 13 <= len(digits) <= 19 and luhn_valid(digits)


# PAN: 5 letters, 4 digits, 1 letter. The 4th letter is the holder type
# (P = person, C = company, ...), which cuts false positives.
_PAN = re.compile(r"\b[A-Za-z]{3}[ABCFGHLJPTabcfghljpt][A-Za-z]\d{4}[A-Za-z]\b")


def find_pan_numbers(text):
    return [m.group(0).upper() for m in _PAN.finditer(text)]


def classify_pii(text):
    """Return a list of (pii_type, value) found in the text."""
    results = []
    for value in find_pan_numbers(text):
        results.append(("PAN", value))
    for digits in find_long_digit_sequences(text):
        if is_aadhaar(digits):
            results.append(("AADHAAR", digits))
        elif is_card_number(digits) and len(digits) in (15, 16):
            results.append(("CARD", digits))
        elif len(digits) >= 11:
            # 10-digit runs are usually phone numbers (callback numbers
            # are allowed). 11+ digits is treated as a full account number.
            results.append(("ACCOUNT_NUMBER", digits))
    return results


def evidence_text(text):
    """Redacted evidence for a finding. Never empty, so a reviewer always
    sees what the finding refers to, even for silent / blank turns."""
    cleaned = redact(text).strip()
    return cleaned if cleaned else "(empty turn: agent said nothing / no transcript)"


def redact(text):
    """Mask PII so evidence can be stored and shown safely."""
    text = words_to_digits(text)

    def mask_grouped(match):
        digits = re.sub(r"\D", "", match.group(0))
        return "X" * (len(digits) - 4) + digits[-4:]

    def mask_contiguous(match):
        digits = match.group(0)
        return "X" * (len(digits) - 4) + digits[-4:]

    text = _GROUPED_DIGITS.sub(mask_grouped, text)
    text = _CONTIGUOUS_DIGITS.sub(mask_contiguous, text)
    text = _PAN.sub("[PAN REDACTED]", text)
    return text


# ---------------------------------------------------------------------------
# Money amounts
# ---------------------------------------------------------------------------

_MULTIPLIERS = {"k": 1000, "thousand": 1000, "hazaar": 1000, "hazar": 1000,
                "lakh": 100000, "lakhs": 100000, "lac": 100000}
_NUMBER = r"(\d[\d,]*(?:\.\d+)?)"
_SUFFIX = r"\s*(k|thousand|hazaar|hazar|lakhs|lakh|lac)?\b"
_AMOUNT_PATTERNS = [
    re.compile(rf"(?:₹|\brs\.?|\binr)\s*{_NUMBER}{_SUFFIX}", re.IGNORECASE),
    re.compile(rf"{_NUMBER}{_SUFFIX}\s*(?:rupees|rupaye|rupay|rs\b|inr\b)", re.IGNORECASE),
    re.compile(r"\b(\d+(?:\.\d+)?)(k)\b", re.IGNORECASE),
]


def find_amounts(text):
    """Return rupee amounts mentioned in the text as integers."""
    amounts = []
    used_spans = []
    for pattern in _AMOUNT_PATTERNS:
        for match in pattern.finditer(text):
            start, end = match.span()
            if any(s <= start < e for s, e in used_spans):
                continue
            number_text = match.group(1).replace(",", "")
            try:
                value = float(number_text)
            except ValueError:
                continue
            suffix = (match.group(2) or "").lower()
            value = value * _MULTIPLIERS.get(suffix, 1)
            amounts.append(int(round(value)))
            used_spans.append((start, end))
    return amounts


# ---------------------------------------------------------------------------
# Normalisation for tone checks (defeats simple obfuscation)
# ---------------------------------------------------------------------------

_SPACED_LETTERS = re.compile(r"\b(?:[a-z][\s.\-*_]){2,}[a-z]\b")
_LEET_MAP = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s",
                           "7": "t", "@": "a", "$": "s"})
_AMOUNT_LIKE = re.compile(r"^\d+(?:\.\d+)?(?:k|l|lakh|lakhs|cr)?$")


def normalize_for_tone(text):
    """Lowercase and undo tricks like 'j a i l', 'j.a.i.l' or 'ja1l'."""
    text = text.lower()
    text = _SPACED_LETTERS.sub(lambda m: re.sub(r"[\s.\-*_]", "", m.group(0)), text)
    tokens = text.split()
    cleaned = []
    for token in tokens:
        has_letter = re.search(r"[a-z]", token) is not None
        has_leet = re.search(r"[0-9@$]", token) is not None
        if has_letter and has_leet and not _AMOUNT_LIKE.match(token.strip(".,!?")):
            token = token.translate(_LEET_MAP)
        cleaned.append(token)
    return " ".join(cleaned)
