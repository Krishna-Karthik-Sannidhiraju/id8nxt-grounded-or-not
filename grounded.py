"""Grounded or not: a tiny deterministic checker for AI answers.

Give it a reference text and an answer. It splits the answer into claims
(sentences), finds the reference sentence each claim resembles most, and
returns a verdict per claim:

    SUPPORTED    the claim's content words are (almost) all in that sentence
    PARTIAL      some, but not all, of the claim is supported
    UNSUPPORTED  little or none of the claim is in the reference
    CONTRADICTS  the claim closely matches a reference sentence but flips
                 its negation, or states a different number

No API, no dependencies: plain Python + the standard library.

Run it:
    python grounded.py --case supported
    python grounded.py --case partial
    python grounded.py --reference-file examples/policy.txt --answer-file examples/answer_supported.txt
    python grounded.py --reference "Returns close in 30 days." --answer "Returns close in 30 days. Free pickup included."
Add --require "30 days" to flag required facts the answer left out.
Add --json for machine-readable output.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

STOPWORDS = {
    "a", "an", "the", "you", "your", "yours", "we", "our", "it", "its",
    "is", "are", "be", "been", "being", "can", "could", "will", "would",
    "may", "might", "to", "of", "for", "in", "on", "at", "by", "with",
    "and", "or", "as", "if", "then", "than", "this", "that", "these",
    "those", "i", "me", "my", "they", "them", "he", "she", "his", "her",
    "after", "before", "within", "go", "goes", "get", "gets",
}

NEGATIONS = {"not", "no", "never", "none", "cannot"}

# Coverage of a claim's content words inside its best-matching reference
# sentence. Deliberately boring round numbers so the rule is explainable.
SUPPORTED_AT = 0.80
PARTIAL_AT = 0.50

# Fictional support policy used by the built-in examples. Written for this
# exercise only; it cites no real company or employer material.
POLICY = (
    "You can return any item within 30 days of delivery for a full refund. "
    "Refunds are paid to the original payment method within 5 business days "
    "of us receiving the returned item. "
    "Opened electronics can be returned, but a 10 percent restocking fee applies. "
    "Items marked final sale cannot be returned. "
    "To start a return, contact support with your order number."
)

# Three core example cases (supported / not supported / in between), plus
# two stretch cases (contradicts the reference, off topic).
CASES = {
    "supported": (
        "You can return an item within 30 days of delivery for a full refund. "
        "Refunds go to your original payment method within 5 business days "
        "after we receive the returned item."
    ),
    "unsupported": (
        "You can return an item within 30 days. "
        "You will also get free express shipping and a gift card on your next order."
    ),
    "partial": "Opened electronics can be returned free of charge.",
    "contradicts": "Final sale items can be returned.",
    "off_topic": "Our Chennai office hosts a chess club.",
}


@dataclass
class ClaimVerdict:
    claim: str
    verdict: str  # SUPPORTED | PARTIAL | UNSUPPORTED | CONTRADICTS
    evidence: str  # closest reference sentence, or "" if none
    score: float  # share of the claim's content words found in evidence
    reason: str


def stem(word: str) -> str:
    """Very small plural/verb stemmer, applied identically to both sides.

    refund/refunds -> refund, shipped/shipping -> ship,
    receive/receiving -> receiv. It is crude on purpose: it only needs to
    make the same word in two texts compare equal, not to be linguistically
    correct.
    """
    if any(ch.isdigit() for ch in word):
        return word
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 5 and word.endswith("ing"):
        word = word[:-3]
        if len(word) > 2 and word[-1] == word[-2]:
            word = word[:-1]
    elif len(word) > 4 and word.endswith("ed"):
        word = word[:-2]
    elif len(word) > 3 and word.endswith("es"):
        word = word[:-2]
    elif len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        word = word[:-1]
    if len(word) > 3 and word.endswith("e"):
        word = word[:-1]
    return word


def tokens(text: str) -> list[str]:
    """Content tokens: lowercased, stopwords dropped, light stemming.

    Negation words and numbers are kept on purpose - counts and 'not'
    are exactly where a confident answer goes wrong.
    """
    text = text.lower().replace("n't", " not")
    words = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text)
    return [stem(w) for w in words if w not in STOPWORDS]


def sentences(text: str) -> list[str]:
    """Split on sentence-ending punctuation followed by whitespace.

    Known simplification: abbreviations such as "e.g." inside a sentence
    can split it wrongly. See README, "Where this gets it wrong".
    """
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def numbers_in(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:\.\d+)?", text.lower().replace(",", "")))


def has_negation(text: str) -> bool:
    text = text.lower().replace("n't", " not")
    words = set(re.findall(r"[a-z]+", text))
    return bool(words & NEGATIONS)


def check_claim(claim: str, reference_sentences: list[str]) -> ClaimVerdict:
    claim_tokens = set(tokens(claim))
    if not claim_tokens:
        return ClaimVerdict(claim, "UNSUPPORTED", "", 0.0,
                            "claim has no content words to check")

    best_sentence, best_tokens, best_score = "", set(), 0.0
    for sentence in reference_sentences:
        ref_tokens = set(tokens(sentence))
        overlap = len(claim_tokens & ref_tokens)
        score = overlap / len(claim_tokens)
        if score > best_score:
            best_sentence, best_tokens, best_score = sentence, ref_tokens, score

    claim_numbers = numbers_in(claim)
    best_numbers = numbers_in(best_sentence)
    negation_conflict = has_negation(claim) != has_negation(best_sentence)
    wrong_numbers = claim_numbers - best_numbers

    if best_score >= PARTIAL_AT and negation_conflict:
        return ClaimVerdict(claim, "CONTRADICTS", best_sentence,
                            round(best_score, 2),
                            "negation differs from the closest reference sentence")
    if best_score >= PARTIAL_AT and wrong_numbers and best_numbers:
        return ClaimVerdict(
            claim, "CONTRADICTS", best_sentence, round(best_score, 2),
            f"number(s) {sorted(wrong_numbers)} in claim, closest sentence has {sorted(best_numbers)}")
    if best_score >= SUPPORTED_AT:
        return ClaimVerdict(claim, "SUPPORTED", best_sentence,
                            round(best_score, 2),
                            "almost all content words appear in the closest reference sentence")
    if best_score >= PARTIAL_AT:
        return ClaimVerdict(claim, "PARTIAL", best_sentence,
                            round(best_score, 2),
                            "only part of the claim appears in the closest reference sentence")
    if best_score == 0:
        reason = "no content words in common with any reference sentence (unsupported / off-topic)"
    else:
        reason = "little of the claim appears in any reference sentence"
    return ClaimVerdict(claim, "UNSUPPORTED", best_sentence,
                        round(best_score, 2), reason)


def check(reference: str, answer: str, required_facts: list[str] | None = None) -> dict:
    """Check every sentence-claim in answer against reference.

    required_facts: optional strings (e.g. "30 days") that a complete
    answer should mention. Facts whose content tokens are not all present
    in the answer are reported in missing_required_facts. This is a
    token-level check, not a semantic one.
    """
    reference_sentences = sentences(reference)
    claims = [check_claim(c, reference_sentences) for c in sentences(answer)]
    answer_tokens = set(tokens(answer))
    missing = [fact for fact in (required_facts or [])
               if not set(tokens(fact)) <= answer_tokens]
    summary: dict[str, int] = {}
    for claim in claims:
        summary[claim.verdict] = summary.get(claim.verdict, 0) + 1
    return {
        "claims": [asdict(c) for c in claims],
        "missing_required_facts": missing,
        "summary": summary,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check which parts of an AI answer a reference text supports.")
    parser.add_argument("--reference", help="reference text (inline)")
    parser.add_argument("--answer", help="AI answer text (inline)")
    parser.add_argument("--reference-file", help="file containing the reference text")
    parser.add_argument("--answer-file", help="file containing the AI answer")
    parser.add_argument("--case", choices=sorted(CASES),
                        help="run a built-in example case against the sample policy")
    parser.add_argument("--require", action="append", default=[],
                        metavar="FACT",
                        help="fact the answer should mention; repeatable, e.g. --require '30 days'")
    parser.add_argument("--json", action="store_true", help="print JSON instead of text")
    args = parser.parse_args(argv)

    if args.case:
        reference, answer = POLICY, CASES[args.case]
    else:
        if not (args.reference or args.reference_file):
            parser.error("give --reference/--reference-file, or use --case")
        if not (args.answer or args.answer_file):
            parser.error("give --answer/--answer-file, or use --case")
        reference = args.reference or Path(args.reference_file).read_text(encoding="utf-8")
        answer = args.answer or Path(args.answer_file).read_text(encoding="utf-8")

    result = check(reference, answer, required_facts=args.require or None)

    if args.json:
        print(json.dumps(result, indent=2))
        return 0
    for claim in result["claims"]:
        print(f"{claim['verdict']:<12} {claim['claim']}")
        if claim["evidence"]:
            print(f"             evidence: {claim['evidence']}")
        print(f"             score={claim['score']:.2f}  {claim['reason']}")
    summary = ", ".join(f"{k}={v}" for k, v in sorted(result["summary"].items()))
    print(f"summary: {summary or 'no claims found'}")
    if result["missing_required_facts"]:
        print("missing required facts: " + "; ".join(result["missing_required_facts"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
