# Grounded or not

A small checker that tells a grounded model answer from a confident wrong
one. Give it a reference document and an AI answer; it returns a verdict
for each claim (sentence) in the answer: which parts the document
supports, and which it doesn't.

No paid API, no dependencies. Plain Python 3 standard library.

## Run it (one command)

```bash
python grounded.py --case supported
python grounded.py --case partial
python grounded.py --reference-file examples/policy.txt --answer-file examples/answer_supported.txt
python grounded.py --reference "Returns close in 30 days." --answer "Returns close in 30 days. Free pickup included."
```

Add `--json` for machine-readable output, or `--require "30 days"`
(repeatable) to flag required facts the answer left out:

```bash
python grounded.py --case partial --require "30 days" --require "original payment method"
```

As a function:

```python
import grounded

result = grounded.check(reference_text, answer_text, required_facts=["30 days"])
for claim in result["claims"]:
    print(claim["verdict"], claim["claim"], "->", claim["evidence"])
print(result["missing_required_facts"])
```

## How it decides

1. Split the answer and the reference into sentences. Each answer
   sentence is a claim.
2. Turn each text into content tokens: lowercase, drop stopwords, keep
   numbers and negation words, apply a tiny stemmer so
   refund/refunds and receive/receiving compare equal.
3. For each claim, find the reference sentence with the highest overlap
   (share of the claim's content tokens present in that sentence).
4. Verdict from that overlap, with two overrides:

   | Verdict | Rule |
   |---|---|
   | SUPPORTED | overlap >= 0.80, no number/negation conflict |
   | PARTIAL | overlap >= 0.50 |
   | UNSUPPORTED | overlap < 0.50 (including no overlap at all: unsupported / off-topic) |
   | CONTRADICTS | overlap >= 0.50 but the claim flips the closest sentence's negation, or states a different number than that sentence |

The score printed with each verdict is that token overlap. It is a
heuristic for ranking, not a probability. The evidence sentence is shown
so a human can check the verdict quickly.

## Examples

`examples/` holds a fictional support policy (`policy.txt`) and answers
to check against it. The three core cases, written for this exercise:

- `answer_supported.txt` - both claims SUPPORTED
- `answer_unsupported.txt` - first claim SUPPORTED; the invented
  free-shipping/gift-card claim is UNSUPPORTED
- `answer_partial.txt` - "in between": PARTIAL. Opened electronics can
  be returned, but the answer drops the restocking fee and adds
  "free of charge", which the policy never says.

Stretch cases:

- `answer_contradicts.txt` - CONTRADICTS (negation flip on final sale)
- `answer_off_topic.txt` - UNSUPPORTED, zero overlap (off topic)
- `--require` flags facts an answer left out (see above)
- A wrong number, e.g. "within 90 days", is CONTRADICTS

`examples/cases.json` lists each case with its expected verdicts.
The same cases are built into `grounded.py` for `--case <name>`.

## Tests

```bash
python -m unittest discover -s tests -v
```

## Where this gets it wrong

Honest limits of a deterministic word-overlap checker:

- Paraphrases fail. "You have a month to send it back" means the same
  as the policy's 30 days but shares almost no content words, so it
  scores UNSUPPORTED.
- Same words, different meaning can pass. Word order, scope and
  conditions ("free if over $50") are invisible to overlap; the partial
  example above is close to this line.
- Negation is a word list (not/no/never/none/cannot), not understanding.
  "Not eligible unless..." would confuse it.
- Numbers only contradict when they differ from numbers in the closest
  sentence. A wrong number in a claim that best matches a number-free
  sentence slips through as PARTIAL/UNSUPPORTED.
- Sentence splitting is naive: abbreviations ("e.g.") can split a
  claim wrongly, and one sentence carrying two claims gets one verdict.
- Required-fact checking is token presence, not whether the fact is
  stated correctly.

## Layout

- `grounded.py` - checker, built-in examples, CLI (the whole project)
- `examples/` - sample policy, answers, `cases.json`
- `tests/test_grounded.py` - unittest suite (stdlib only)
- `SUBMISSION_DRAFT.md` - draft answers for the submission form

The sample policy is fictional and written for this exercise. The repo
contains no secrets and no employer code.
