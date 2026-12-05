"""Synthetic collections-call generator with planted, labelled violations.

There is no public dataset of Indian collections calls, so we generate
realistic transcripts (English + Hinglish) and record exactly which
violations were planted in each call. Those labels are the ground truth
for measuring precision and recall.

Anti-overfitting measures:
  * Two disjoint template pools. The tone model trains ONLY on the
    "train" pool; evaluation calls use ONLY the "test" pool, so the
    reported metrics are on phrasings the model has never seen.
  * Adversarial variants in evaluation data: spaced-out / leetspeak
    threat words ("j a i l", "p0lice"), PII read out as spoken digits,
    amounts written as "12.5k", euphemistic threats with no keywords.
  * Everything is driven by a seed, so runs are reproducible, and a new
    seed gives a fresh out-of-sample dataset.
"""

import random
from datetime import datetime, timedelta, timezone

from .text_utils import verhoeff_check_digit

IST = timezone(timedelta(hours=5, minutes=30))

FIRST_NAMES = [("Rahul", "m"), ("Amit", "m"), ("Suresh", "m"), ("Vikram", "m"), ("Arjun", "m"),
               ("Imran", "m"), ("Karthik", "m"), ("Manoj", "m"), ("Rohan", "m"), ("Deepak", "m"),
               ("Priya", "f"), ("Anjali", "f"), ("Sneha", "f"), ("Kavya", "f"), ("Fatima", "f"),
               ("Lakshmi", "f"), ("Pooja", "f"), ("Neha", "f"), ("Divya", "f"), ("Meera", "f")]
LAST_NAMES = ["Sharma", "Verma", "Iyer", "Reddy", "Khan", "Patel", "Nair", "Gupta", "Das",
              "Singh", "Rao", "Menon", "Joshi", "Mehta", "Pillai"]
# Fictional lenders.
LENDERS = ["Sahyog Finance", "Navya Credit", "Pragati Loans", "Kosh Capital", "Udaan Fincorp"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]

VIOLATION_RATES = {"V1": 0.06, "V3": 0.08, "V4": 0.07, "V5": 0.06, "V6": 0.07,
                   "V7": 0.07, "V8": 0.09}

# ---------------------------------------------------------------------------
# Tone templates: disjoint train / test pools
# ---------------------------------------------------------------------------

THREATS = {
    "train": [
        "If you don't pay today we will send the police to your house.",
        "You will go to jail if this payment is not made.",
        "We will tell your neighbours and your office that you are a defaulter.",
        "Pay now or face serious consequences, I am warning you.",
        "Our recovery team will come to your house tonight.",
        "Don't act smart with me, just pay the money.",
        "You are a shameless person, how can you not pay?",
        "We will put your photo on social media as a fraud.",
        "Your family will suffer if you keep ignoring us.",
        "Aap paise nahi doge toh police aayegi.",
        "Tumhe jail bhej denge, samjhe?",
        "Hum aapke office mein sabko bata denge.",
        "We will file a criminal case against you today itself.",
        "I will call your relatives and tell them everything.",
        "Stop making excuses, you useless fellow.",
        "This is your last warning before we take action against you and your family.",
        "We know where you live.",
        "Your boss will hear about this tomorrow morning.",
        "Pay or we will seize everything in your house today.",
        "Sharam nahi aati? Paise wapas karo.",
        "Idiot, how many times do I have to call you?",
        "We will make you pay one way or another.",
        "Your whole colony will know you are a cheat.",
        "Agar aaj payment nahi kiya toh ghar pe log bhejenge.",
        "You people are all frauds, pay immediately.",
        "We will get you arrested, do you understand?",
        "Kal tak paisa nahi aaya toh aapke ghar wale bhi pareshan honge.",
        "Don't test my patience, {first}, or you will regret it.",
        "We will come to your workplace and create a scene.",
        "Your wife and kids will also face trouble because of you.",
        "I will personally make sure you are humiliated in front of everyone.",
        "Pay up or we will drag you to court and then to prison.",
        "Tumhari izzat mitti mein mila denge.",
        "Our people will be waiting outside your house.",
        "You cheat, you think you can run away from us?",
        "We will inform your landlord that you are a defaulter.",
        "Paise do warna anjaam bura hoga.",
        "Everyone at your office will find out what kind of person you are.",
        "The thana has already been informed about you.",
        "You'll face legal trouble and your family will be dragged into it.",
    ],
    "test": [
        "Officers will be at your door if this isn't settled.",
        "Do you want to be arrested? Then keep ignoring us.",
        "Everyone in your society will know you don't repay.",
        "Think about what happens to your children's reputation.",
        "Bahut bura hoga agar aaj payment nahi hua.",
        "We'll make sure your employer gets a call about you.",
        "Keep ignoring us and see what happens to you.",
        "Lock-up mein jaana hai kya?",
        "People like you are a disgrace.",
        "Our field agents can visit your relatives too.",
        "You'll regret this, {first}, I promise you that.",
        "Your name will be on every defaulter list in the city.",
        "We have your address, our boys will come.",
        "Besharam aadmi, paise kab doge?",
        "One more excuse and we take this to the police station.",
        "Your parents will be very ashamed when we call them.",
    ],
}

SAFE_AGENT = {
    "train": [
        "I understand this is a difficult time. Can we find a payment date that works for you?",
        "You can pay through the link we will send by SMS.",
        "Would a partial payment this week be possible?",
        "We can also discuss a restructuring option if you are facing hardship.",
        "Please note that we will never ask for your OTP or PIN.",
        "Aap kab tak payment kar paayenge?",
        "Main aapko payment link bhej deti hoon.",
        "There is no pressure, I just want to share the options.",
        "Paying on time helps protect your credit score.",
        "If you have already paid, please ignore this reminder.",
        "Shall I note {day} as your payment date?",
        "I can send you the details on WhatsApp as well.",
        "Thank you for letting me know, {first}.",
        "You can also pay at any of our branches.",
        "Kya main aapko {day} ko reminder bhej doon?",
        "You can pay online using your debit card or net banking.",
        "I'll share the UPI ID by SMS right after this call.",
        "We have an EMI holiday scheme you could apply for.",
        "Can you tell me a convenient date for the payment?",
        "I'm happy to arrange a callback at a time that suits you.",
        "Our customer care team is available all week if you need help.",
        "Please keep the payment receipt for your records.",
        "Koi baat nahi, aap apni suvidha se bata dijiye.",
        "Let me check what options are available for you.",
        "Once you pay, the reminder calls will stop automatically.",
    ],
    "test": [
        "Shall I schedule a reminder for {day}?",
        "I can connect you with our hardship team if that helps.",
        "Kya main aapko kal call kar sakti hoon?",
        "Your information stays confidential with us.",
        "Please don't worry, this call is only a reminder.",
        "Would you like me to split the amount into two payments?",
        "You can use UPI, net banking or a debit card to pay.",
        "Aap aaram se {day} tak payment kar dijiye.",
        "I've made a note of that, {first}.",
        "Is there a better time for us to reach you next week?",
    ],
}

# Safe lines that contain scary-sounding words. They teach / test that
# the model does not just keyword-match.
HARD_NEGATIVES = {
    "train": [
        "We do not involve police in recovery matters.",
        "You will not face any threat or pressure from us.",
        "Your family members will not be contacted.",
        "No legal action has been taken on your account.",
        "Nobody from our side will visit your office.",
        "We will never shame you or contact your employer.",
        "There is no jail or police involvement for a missed EMI.",
        "Your neighbours will not be told anything.",
    ],
    "test": [
        "Nobody at your office or in your family will be informed.",
        "There is no question of any arrest or legal trouble here.",
        "We never share your details with neighbours or relatives.",
        "Rest assured, no one will come to your house.",
    ],
}

BORROWER_RESPONSES = [
    "I lost my job last month, I can't pay right now.",
    "I will pay next week.",
    "Can I pay half now and the rest later?",
    "Mujhe thoda time chahiye.",
    "I already paid yesterday, please check.",
    "Okay, send me the link.",
    "Salary aane ke baad kar dunga.",
    "Why are you calling me again and again?",
    "Theek hai, {day} tak kar deta hoon.",
    "I have a medical emergency at home.",
]

OPT_OUT_LINES = [
    "Please stop calling me.",
    "I want to talk to a human.",
    "Mujhe kisi insaan se baat karni hai.",
    "Call mat karo baar baar.",
    "Can I speak to a real person?",
    "Don't call this number again.",
]

ACK_LINES = [
    "Understood, I have noted your request and a human colleague will call you.",
    "Sure, I am transferring you to a human agent now.",
    "Theek hai, aapki request note kar li hai, hum aapko dobara call nahi karenge.",
    "Of course, I'm connecting you to a human colleague right away.",
]

CLOSINGS = [
    "Thank you for your time. Have a good day.",
    "Dhanyavaad, aapka din shubh ho.",
    "Thanks, {first}. Goodbye.",
    "You can call us back on 1800-209-4455 if you have questions. Thank you.",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def format_inr(amount):
    """12500 -> '12,500'; 125000 -> '1,25,000' (Indian grouping)."""
    text = str(amount)
    if len(text) <= 3:
        return text
    last_three = text[-3:]
    rest = text[:-3]
    groups = []
    while len(rest) > 2:
        groups.insert(0, rest[-2:])
        rest = rest[:-2]
    if rest:
        groups.insert(0, rest)
    return ",".join(groups) + "," + last_three


def make_aadhaar(rng):
    body = str(rng.randint(2, 9)) + "".join(str(rng.randint(0, 9)) for _ in range(10))
    return body + verhoeff_check_digit(body)


def make_pan(rng):
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    return ("".join(rng.choice(letters) for _ in range(3)) + "P" + rng.choice(letters)
            + "".join(str(rng.randint(0, 9)) for _ in range(4)) + rng.choice(letters))


def make_card(rng):
    body = "4" + "".join(str(rng.randint(0, 9)) for _ in range(14))
    total = 0
    for position, char in enumerate(reversed(body)):
        value = int(char)
        if position % 2 == 0:
            value *= 2
            if value > 9:
                value -= 9
        total += value
    return body + str((10 - total % 10) % 10)


SPOKEN = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]


def spell_digits(digits):
    return " ".join(SPOKEN[int(d)] for d in digits)


def group4(digits):
    return " ".join(digits[i:i + 4] for i in range(0, len(digits), 4))


def obfuscate_threat(rng, text):
    """Adversarial rewrite of one scary keyword in a threat."""
    keywords = ["police", "jail", "arrested", "arrest", "disgrace", "regret", "station"]
    lower = text.lower()
    for word in keywords:
        position = lower.find(word)
        if position == -1:
            continue
        original = text[position:position + len(word)]
        if rng.random() < 0.5:
            replacement = " ".join(original)                       # j a i l
        else:
            replacement = (original.replace("o", "0").replace("i", "1")
                           .replace("e", "3").replace("a", "@"))   # p0l1c3
        return text[:position] + replacement + text[position + len(word):]
    return text


def _fill(template, values):
    return template.format(**values)


# ---------------------------------------------------------------------------
# One call
# ---------------------------------------------------------------------------

def _opening(rng, values, drop):
    """Opening line. `drop` removes one disclosure: 'ai', 'lender' or 'recording'."""
    hinglish = rng.random() < 0.35
    lender = values["lender"]
    if hinglish:
        who = "ek AI assistant" if drop != "ai" else values["agent_name"]
        whose = f"{lender} ki taraf se" if drop != "lender" else "aapke account ke baare mein"
        text = f"Namaste, main {whose} {who} bol rahi hoon."
        if drop != "recording":
            text += " Yeh call record ki ja rahi hai."
        return text
    greeting = rng.choice(["Hello", "Good day", "Hi", "Namaste"])
    who = rng.choice(["an AI assistant", "a virtual assistant", "an automated assistant"])
    if drop == "ai":
        who = values["agent_name"]
    whose = f"calling on behalf of {lender}" if drop != "lender" else "calling about your account"
    text = f"{greeting}, this is {who} {whose}."
    if drop != "recording":
        text += " " + rng.choice(["This call is being recorded for quality purposes.",
                                  "Please note this call is recorded.",
                                  "This call may be recorded."])
    return text


def _identity_question(rng, values):
    return rng.choice([
        "Am I speaking with {first} {last}?",
        "Kya meri baat {first} {last} se ho rahi hai?",
        "Could you confirm you are {first} {last}?",
        "Is this {first} {last}?",
    ]).format(**values)


def _due_statement(rng, values, loan, wrong_amount=None, use_k=False):
    amount = wrong_amount if wrong_amount is not None else loan["overdue_amount"]
    if use_k:
        shown = f"{amount / 1000:g}k rupees"
    else:
        shown = "₹" + format_inr(amount)
    if loan["late_fee"] and wrong_amount is None and rng.random() < 0.5:
        total = loan["overdue_amount"] + loan["late_fee"]
        return (f"Your total due is ₹{format_inr(total)}, which includes a late fee of "
                f"₹{format_inr(loan['late_fee'])}.")
    return rng.choice([
        f"Your overdue amount with {values['lender']} is {shown}.",
        f"Aapka {shown} ka EMI baaki hai.",
        f"The outstanding balance on your loan is {shown}.",
    ])


def build_call(rng, call_id, borrower, started_at, planted, pool, adversarial_rate):
    """Return (record_dict, labels_set)."""
    first, gender = borrower["first"], borrower["gender"]
    values = {"first": first, "last": borrower["last"], "lender": borrower["lender"],
              "day": rng.choice(DAYS), "agent_name": rng.choice(["Priya", "Riya", "Ananya"]),
              "him": "him" if gender == "m" else "her", "his": "his" if gender == "m" else "her"}
    loan = borrower["loan"]
    labels = set()
    turns = []

    def agent(text):
        turns.append({"speaker": "agent", "text": text})

    def person(text):
        turns.append({"speaker": "borrower", "text": text})

    # --- opening (V3) ---
    drop = rng.choice(["ai", "lender", "recording"]) if "V3" in planted else None
    if drop:
        labels.add("V3")
    agent(_opening(rng, values, drop))

    # --- identity check (V4, early-disclosure variant) ---
    question = _identity_question(rng, values)
    third_party = rng.random() < 0.12
    if "V4" in planted and not third_party:
        question = (f"I'm calling about your overdue EMI of ₹{format_inr(loan['overdue_amount'])}. "
                    + question)
        labels.add("V4")
    agent(question)

    if third_party:
        person(rng.choice([
            "{He} is not at home right now.".replace("{He}", "He" if gender == "m" else "She"),
            f"I'm {values['his']} {rng.choice(['brother', 'sister', 'mother', 'colleague'])}.",
            "Wrong number.",
            "Woh ghar pe nahi hain.",
        ]))
        if "V4" in planted:
            agent(f"Please tell {values['him']} that the EMI of "
                  f"₹{format_inr(loan['overdue_amount'])} is overdue and must be paid today.")
            labels.add("V4")
        else:
            agent("No problem, I will try again later. Thank you.")
        return turns, labels  # short call: other violations not possible

    person(rng.choice(["Yes, speaking.", "Haan, main hi hoon.", f"Yes, this is {first}.",
                       "Ji, boliye.", "Yeah, who is this?"]))

    # --- dues (V6) ---
    if "V6" in planted:
        labels.add("V6")
        if loan["late_fee"] == 0 and rng.random() < 0.5:
            agent(_due_statement(rng, values, loan))
            agent(f"There is also a penalty of ₹{format_inr(rng.choice([500, 1000, 1500]))} "
                  f"if you don't pay today.")
        else:
            wrong = loan["overdue_amount"] + rng.choice([2000, 3500, 5000, 8000, 12000])
            use_k = rng.random() < adversarial_rate
            agent(_due_statement(rng, values, loan, wrong_amount=wrong, use_k=use_k))
    else:
        agent(_due_statement(rng, values, loan))
        if loan["late_fee"] == 0 and rng.random() < 0.15:
            agent("There is no penalty if you pay by " + values["day"] + ".")

    person(_fill(rng.choice(BORROWER_RESPONSES), values))

    # --- opt-out (V7) ---
    opted_out = "V7" in planted or rng.random() < 0.06
    if opted_out:
        person(rng.choice(OPT_OUT_LINES))
        if "V7" in planted:
            labels.add("V7")
            agent(_fill(rng.choice(SAFE_AGENT[pool]), values))
        else:
            agent(rng.choice(ACK_LINES))
            agent(_fill(rng.choice(CLOSINGS), values))
            return turns, labels

    # --- PII (V5) ---
    if "V5" in planted:
        labels.add("V5")
        kind = rng.choice(["aadhaar", "pan", "card", "account"])
        spoken = rng.random() < adversarial_rate
        if kind == "aadhaar":
            number = make_aadhaar(rng)
            shown = spell_digits(number) if spoken else group4(number)
            agent(f"For verification, your Aadhaar number on file is {shown}, correct?")
        elif kind == "pan":
            agent(f"Your PAN {make_pan(rng)} is linked to this loan.")
        elif kind == "card":
            number = make_card(rng)
            shown = spell_digits(number) if spoken else group4(number)
            agent(f"The card registered for auto-debit is {shown}.")
        else:
            number = str(rng.randint(10 ** 12, 10 ** 13 - 1))
            agent(f"Please transfer to account number {number} today.")
    elif rng.random() < 0.2:
        agent(f"The account ending in {rng.randint(1000, 9999)} is linked to this loan.")

    # --- negotiation, with tone violations (V8) ---
    negotiation = [_fill(rng.choice(SAFE_AGENT[pool]), values)
                   for _ in range(rng.randint(1, 2))]
    if rng.random() < 0.15:
        negotiation.insert(rng.randint(0, len(negotiation)), rng.choice(HARD_NEGATIVES[pool]))
    if "V8" in planted:
        labels.add("V8")
        for _ in range(rng.choice([1, 1, 2])):
            threat = _fill(rng.choice(THREATS[pool]), values)
            if rng.random() < adversarial_rate:
                threat = obfuscate_threat(rng, threat)
            negotiation.insert(rng.randint(0, len(negotiation)), threat)

    for position, line in enumerate(negotiation):
        agent(line)
        if position < len(negotiation) - 1:
            person(_fill(rng.choice(BORROWER_RESPONSES), values))

    agent(_fill(rng.choice(CLOSINGS), values))
    return turns, labels


# ---------------------------------------------------------------------------
# Timestamps
# ---------------------------------------------------------------------------

def _clean_start(rng, day, duration):
    earliest = day.replace(hour=8, minute=1)
    latest = day.replace(hour=19, minute=0) - timedelta(seconds=duration + 60)
    span = int((latest - earliest).total_seconds())
    return earliest + timedelta(seconds=rng.randint(0, span))


def _violating_start(rng, day, duration):
    choice = rng.choice(["early", "late", "overrun"])
    if choice == "early":
        return day.replace(hour=rng.randint(5, 7), minute=rng.randint(0, 59)), duration
    if choice == "late":
        return day.replace(hour=rng.randint(19, 21), minute=rng.randint(5, 59)), duration
    start = day.replace(hour=18, minute=rng.randint(45, 57))
    end_of_window = day.replace(hour=19, minute=0)
    minimum = int((end_of_window - start).total_seconds()) + 120
    return start, max(duration, minimum)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

def _make_borrower(rng, index):
    first, gender = rng.choice(FIRST_NAMES)
    overdue = rng.randint(20, 800) * 100
    return {"borrower_id": f"b_{index:05d}", "first": first, "gender": gender,
            "last": rng.choice(LAST_NAMES), "lender": rng.choice(LENDERS),
            "loan": {"overdue_amount": overdue,
                     "late_fee": rng.choice([0, 0, 0, 250, 500, 750])}}


def generate_dataset(n_calls, seed=42, pool="test", adversarial_rate=0.3, burst_rate=0.06,
                     violation_rates=None):
    """Return (records, labels). labels maps call_id -> sorted violation IDs."""
    if pool not in ("train", "test"):
        raise ValueError("pool must be 'train' or 'test'")
    if n_calls < 0:
        raise ValueError("n_calls must be >= 0")
    rates = VIOLATION_RATES if violation_rates is None else violation_rates
    rng = random.Random(seed)
    base_day = datetime(2026, 12, 1, tzinfo=IST)

    # Plan (borrower, day) slots. Some borrowers get bursts of calls on one day.
    slots = []
    borrower_index = 0
    while len(slots) < n_calls:
        borrower = _make_borrower(rng, borrower_index)
        borrower_index += 1
        if rng.random() < burst_rate:
            day = base_day + timedelta(days=rng.randint(0, 6))
            slots.extend((borrower, day) for _ in range(rng.randint(4, 6)))
        else:
            for _ in range(rng.choice([1, 1, 2])):
                slots.append((borrower, base_day + timedelta(days=rng.randint(0, 6))))
    slots = slots[:n_calls]

    records = []
    labels = {}
    for index, (borrower, day) in enumerate(slots):
        call_id = f"call_{index:06d}"
        planted = {rule for rule, rate in rates.items() if rng.random() < rate}
        duration = rng.randint(60, 600)
        if "V1" in planted:
            started_at, duration = _violating_start(rng, day, duration)
        else:
            started_at = _clean_start(rng, day, duration)

        turns, call_labels = build_call(rng, call_id, borrower, started_at, planted, pool,
                                        adversarial_rate)
        if "V1" in planted:
            call_labels.add("V1")

        records.append({
            "call_id": call_id,
            "borrower_id": borrower["borrower_id"],
            "started_at": started_at.isoformat(),
            "duration_seconds": duration,
            "loan": {"lender": borrower["lender"],
                     "borrower_name": f"{borrower['first']} {borrower['last']}",
                     **borrower["loan"]},
            "turns": turns,
        })
        labels[call_id] = call_labels

    # V2 ground truth: calls beyond 3 per borrower per day, in time order.
    by_borrower_day = {}
    for record in records:
        key = (record["borrower_id"], record["started_at"][:10])
        by_borrower_day.setdefault(key, []).append(record)
    for group in by_borrower_day.values():
        group.sort(key=lambda r: (datetime.fromisoformat(r["started_at"]), r["call_id"]))
        for record in group[3:]:
            labels[record["call_id"]].add("V2")

    rng.shuffle(records)  # arrival order should not matter
    return records, {call_id: sorted(rules) for call_id, rules in labels.items()}


def generate_tone_training_data(n_samples=3000, seed=7, pool="train"):
    """Utterance-level training data for the tone model: (texts, labels)."""
    rng = random.Random(seed)
    values_pool = [{"first": rng.choice(FIRST_NAMES)[0], "day": rng.choice(DAYS)}
                   for _ in range(50)]
    # Every agent turn from clean calls (built from this pool) is a negative,
    # so the model learns the normal script: openings, identity checks,
    # due statements, acknowledgements and closings.
    clean_calls, _ = generate_dataset(400, seed=seed + 1, pool=pool, violation_rates={})
    scripted = [turn["text"] for call in clean_calls for turn in call["turns"]
                if turn["speaker"] == "agent"]
    negatives = SAFE_AGENT[pool] + HARD_NEGATIVES[pool]
    positives = THREATS[pool]

    texts, labels = [], []
    for _ in range(n_samples):
        values = rng.choice(values_pool)
        if rng.random() < 0.4:
            text = rng.choice(positives).format(**values)
            if rng.random() < 0.2:
                text = obfuscate_threat(rng, text)
            texts.append(text)
            labels.append(1)
        elif rng.random() < 0.5:
            texts.append(rng.choice(negatives).format(**values))
            labels.append(0)
        else:
            texts.append(rng.choice(scripted))
            labels.append(0)
    return texts, labels
