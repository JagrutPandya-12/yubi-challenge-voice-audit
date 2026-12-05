# AI assistance log (full log; SUBMISSION.md section 8 summarises it)

## 1. Opt-out acknowledgement regex was too permissive (V7 recall 0.90)
- What the AI wrote: ACKNOWLEDGEMENT pattern included a bare `connect(ing)? you`.
- Symptom: first end-to-end run showed V7 recall of 0.90 on planted data.
- Diagnosis: inspected the missed calls. Borrower said "Don't call this number again";
  agent replied "I can connect you with our hardship team if that helps" and kept going.
  The bare `connect you` matched, so the rule treated an unrelated upsell as compliance.
- Fix: require the connection target to be a human (`connect you to a human / colleague /
  representative / supervisor ...`). Re-ran: V7 recall back to 1.0 with no new false positives.

## 2. Tone model flagged routine identity questions as threats
- What the AI wrote: tone-model negatives were only the hand-written "safe" lines.
- Symptom: "Could you confirm you are Rohan Rao?" scored >= 0.8 (V8 false positive).
- Diagnosis: the model had never seen ordinary scripted agent turns (identity checks,
  openings, due statements) as negatives, so overlap like "you are" with a threat
  template ("You are a shameless person") dominated.
- Fix: train negatives now include every agent turn from clean synthetic calls built from
  the train pool, so the model learns the normal script.

## 3. Negated reassurances scored as threats (V8 precision 0.50)
- Symptom: "Rest assured, no one will come to your house" and "Nobody at your office ...
  will be informed" were flagged as threats on the held-out pool.
- Diagnosis: bag-of-words TF-IDF ignores word order, so "no one will come to your house"
  looks almost identical to the training threat "Our recovery team will come to your house".
- Fix: classic negation scoping from sentiment analysis - tokens after a negator (no, not,
  never, nobody, nahi ...) up to the clause end get a `neg_` prefix before vectorising.
  Held-out V8 precision went 0.50 -> 1.00 and recall 0.70 -> 0.83, without touching the
  test templates (thresholds were not re-tuned on test data).

## 4. Blank evidence on findings for silent agent turns (caught by property test I6)
- Symptom: Hypothesis found a call where the borrower says "Please stop calling me" and the
  next agent turn is an empty string (silence / dropped STT segment). V7 fired correctly,
  but the finding's evidence was "", so a reviewer would see a violation with nothing to read.
- Fix: all turn-level findings now go through `evidence_text()`, which redacts PII and
  substitutes an explicit "(empty turn ...)" marker for blank text.

## 5. Veiled third-party threat passed silently (found with hand-written samples)
- Symptom: sample call s09 ("Our field agents can visit your relatives too.") came out PASS.
  The classifier scored it 0.31, just under the 0.35 review threshold, and the safety-net
  lexicon only contained single words like "jail" and "police".
- Diagnosis: RBI rules explicitly forbid threatening to involve family, neighbours or the
  employer, but nothing in the system encoded that pattern.
- Fix: lexicon extended with third-party-contact phrases ("visit/call/inform your
  relatives/family/office/boss ..."), still negation-aware. The lexicon can only route an
  utterance to review, never clear one, so precision cannot drop. Full run: violating calls
  that passed went 16 -> 8, V8 recall incl. review 0.895 -> 0.916, zero new false violations.
