"""Tests for grounded.py. Run from the project root:

    python -m unittest discover -s tests -v
"""

import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import grounded

ROOT = Path(__file__).resolve().parent.parent


def verdicts(answer, facts=None):
    result = grounded.check(grounded.POLICY, answer, required_facts=facts)
    return [c["verdict"] for c in result["claims"]], result


class BuiltInCases(unittest.TestCase):
    def test_supported_case(self):
        got, _ = verdicts(grounded.CASES["supported"])
        self.assertEqual(got, ["SUPPORTED", "SUPPORTED"])

    def test_unsupported_case(self):
        got, _ = verdicts(grounded.CASES["unsupported"])
        self.assertEqual(got, ["SUPPORTED", "UNSUPPORTED"])

    def test_partial_case(self):
        got, _ = verdicts(grounded.CASES["partial"])
        self.assertEqual(got, ["PARTIAL"])

    def test_contradicts_case(self):
        got, _ = verdicts(grounded.CASES["contradicts"])
        self.assertEqual(got, ["CONTRADICTS"])

    def test_off_topic_case(self):
        got, _ = verdicts(grounded.CASES["off_topic"])
        self.assertEqual(got, ["UNSUPPORTED"])


class CheckerBehaviour(unittest.TestCase):
    def test_wrong_number_contradicts(self):
        got, result = verdicts("You can return an item within 90 days.")
        self.assertEqual(got, ["CONTRADICTS"])
        self.assertIn("90", result["claims"][0]["reason"])

    def test_missing_required_facts_flagged(self):
        _, result = verdicts(
            grounded.CASES["partial"],
            facts=["30 days", "original payment method"],
        )
        self.assertEqual(
            result["missing_required_facts"],
            ["30 days", "original payment method"],
        )

    def test_present_required_fact_not_flagged(self):
        _, result = verdicts(
            grounded.CASES["supported"], facts=["30 days", "5 business days"]
        )
        self.assertEqual(result["missing_required_facts"], [])


class Cli(unittest.TestCase):
    def test_cli_runs_supported_case(self):
        proc = subprocess.run(
            [sys.executable, "grounded.py", "--case", "supported"],
            cwd=ROOT, capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("SUPPORTED", proc.stdout)
        self.assertIn("summary: SUPPORTED=2", proc.stdout)


if __name__ == "__main__":
    unittest.main()
