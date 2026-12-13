"""Unit tests for the MADR / Nygard ADR.md importer and exporter."""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from devils_advocate.adr import (
    ADRRecord,
    adr_to_trial,
    export_verdict_to_adr,
    import_adr_file,
    parse_adr,
)
from devils_advocate.engine import DialecticalTrial, evaluate_trial
from devils_advocate.models import ArgumentNode, InferenceRule

SAMPLE_ADR = """# 3. Adopt Event-Sourced Microservices

## Status
proposed

## Context
Checkout and billing must scale independently during flash sales, but the
current modular monolith couples them in a single deployable unit.

## Decision
Adopt event-sourced microservices for checkout and billing with Kafka outbox.

## Consequences
Positive: independent deploys and team autonomy.
Negative: increased operational complexity and cross-service latency.
"""


class TestADRImport(unittest.TestCase):
    def test_parse_adr_mad_fields(self) -> None:
        adr = parse_adr(SAMPLE_ADR, source_path="docs/adr/0003-microservices.md")
        self.assertEqual(adr.title, "3. Adopt Event-Sourced Microservices")
        self.assertEqual(adr.status, "proposed")
        self.assertIn("scale independently", adr.context)
        self.assertIn("Kafka outbox", adr.decision)
        self.assertIn("team autonomy", adr.consequences)
        self.assertEqual(adr.source_lineage, "0003-microservices")

    def test_parse_adr_defaults_status(self) -> None:
        adr = parse_adr("# Title\n\n## Decision\nDo it.\n")
        self.assertEqual(adr.status, "proposed")
        self.assertEqual(adr.title, "Title")

    def test_adr_to_trial_structure(self) -> None:
        adr = parse_adr(SAMPLE_ADR)
        trial = adr_to_trial(adr, trial_id="adr-003")
        self.assertEqual(trial.trial_id, "adr-003")
        self.assertEqual(trial.proposition, "3. Adopt Event-Sourced Microservices")
        self.assertEqual(len(trial.arguments), 2)
        arg = trial.arguments["adr-003-A1"]
        self.assertEqual(arg.claim, "Adopt event-sourced microservices for checkout and billing with Kafka outbox.")
        self.assertEqual(arg.stance, "pro")
        self.assertEqual(len(arg.premises), 1)
        self.assertEqual(arg.premises[0].status, "hypothetical")
        self.assertIn("Status: proposed", arg.notes)
        self.assertIn("team autonomy", arg.notes)
        counter = trial.arguments["adr-003-C1"]
        self.assertEqual(counter.stance, "con")
        self.assertIn("increased operational complexity", counter.claim)

    def test_import_adr_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "adr.md"
            p.write_text(SAMPLE_ADR, encoding="utf-8")
            trial = import_adr_file(p, trial_id="adr-file-01")
            self.assertIsInstance(trial, DialecticalTrial)
            self.assertEqual(trial.proposition, "3. Adopt Event-Sourced Microservices")

    def test_nygard_style_without_status(self) -> None:
        nygard = "# Record decision\n\n## Context\nWe need X.\n\n## Decision\nDo X.\n\n## Consequences\nY happens.\n"
        adr = parse_adr(nygard)
        self.assertEqual(adr.title, "Record decision")
        self.assertEqual(adr.status, "proposed")


STANDARD_ADR = """# Use Plain JUnit5 for advanced test assertions

## Context and Problem Statement

How to write readable test assertions?

## Considered Options

* Plain JUnit5
* Hamcrest

## Decision Outcome

Chosen option: "Plain JUnit5", because it is a standard framework

### Consequences

* Good, because readable assertions
* Bad, because version coupling

## Pros and Cons of the Options

### Plain JUnit5

* Good, because standard
* Bad, because few extensions
"""


class TestADRExport(unittest.TestCase):
    def test_export_verdict_injects_section(self) -> None:
        t2 = DialecticalTrial(trial_id="adr-003", proposition="Do X")
        t2.add_argument(
            ArgumentNode(
                arg_id="adr-003-A1",
                claim="Do X",
                stance="pro",
                premises=[],
                rule=InferenceRule(rule_id="adr-003-R1", kind="defeasible", label="R"),
            )
        )
        verdict = evaluate_trial(t2)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "adr.md"
            p.write_text(SAMPLE_ADR, encoding="utf-8")
            out = export_verdict_to_adr(p, t2, verdict)
            self.assertIn("## Verdict (Devil's Advocate)", out)
            self.assertIn("Grounded IN:", out)
            self.assertIn("Status:", out)
            written = p.read_text(encoding="utf-8")
            self.assertIn("## Verdict (Devil's Advocate)", written)

    def test_export_replaces_existing_verdict_section(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "adr.md"
            p.write_text(SAMPLE_ADR + "\n\n## Verdict (Devil's Advocate)\n\n- old\n", encoding="utf-8")
            trial = import_adr_file(p)
            verdict = evaluate_trial(trial)
            export_verdict_to_adr(p, trial, verdict)
            written = p.read_text(encoding="utf-8")
            self.assertEqual(written.count("## Verdict (Devil's Advocate)"), 1)
            self.assertNotIn("- old", written)

    def test_export_leaves_rest_of_adr_alone(self) -> None:
        doc = (
            "# Title\n"
            "\n"
            "Intro preamble.\n"
            "\n"
            "## Zzz Custom Section\n"
            "keep me\n"
            "\n"
            "## Context\n"
            "We need X.\n"
        )
        t2 = DialecticalTrial(trial_id="adr-003", proposition="Do X")
        t2.add_argument(
            ArgumentNode(
                arg_id="adr-003-A1",
                claim="Do X",
                stance="pro",
                premises=[],
                rule=InferenceRule(rule_id="adr-003-R1", kind="defeasible", label="R"),
            )
        )
        verdict = evaluate_trial(t2)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "adr.md"
            p.write_text(doc, encoding="utf-8")
            out = export_verdict_to_adr(p, t2, verdict)
            self.assertIn("Intro preamble.", out)
            self.assertIn("## Zzz Custom Section", out)
            self.assertIn("keep me", out)
            self.assertEqual(out.count("## Verdict (Devil's Advocate)"), 1)
            self.assertIn("## Context\nWe need X.", out)

    def test_export_replaces_verdict_mid_document(self) -> None:
        doc = SAMPLE_ADR + "\n\n## Verdict (Devil's Advocate)\n\n- old\n\n## Notes\nkeep notes\n"
        t2 = DialecticalTrial(trial_id="adr-003", proposition="Do X")
        t2.add_argument(
            ArgumentNode(
                arg_id="adr-003-A1",
                claim="Do X",
                stance="pro",
                premises=[],
                rule=InferenceRule(rule_id="adr-003-R1", kind="defeasible", label="R"),
            )
        )
        verdict = evaluate_trial(t2)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "adr.md"
            p.write_text(doc, encoding="utf-8")
            out = export_verdict_to_adr(p, t2, verdict)
            self.assertEqual(out.count("## Verdict (Devil's Advocate)"), 1)
            self.assertNotIn("- old", out)
            self.assertIn("## Notes", out)
            self.assertIn("keep notes", out)

    def test_export_dry_run_does_not_write(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "adr.md"
            p.write_text(SAMPLE_ADR, encoding="utf-8")
            trial = import_adr_file(p)
            verdict = evaluate_trial(trial)
            export_verdict_to_adr(p, trial, verdict, dry_run=True)
            self.assertEqual(p.read_text(encoding="utf-8"), SAMPLE_ADR)


class TestStandardMADRImport(unittest.TestCase):
    def test_parse_standard_madr_sections(self) -> None:
        adr = parse_adr(STANDARD_ADR, source_path="docs/adr/0001.md")
        self.assertIn("How to write readable test assertions?", adr.context)
        self.assertIn('Chosen option: "Plain JUnit5"', adr.decision)
        self.assertIn("Plain JUnit5", adr.options)
        self.assertIn("readable assertions", adr.positive_consequences)
        self.assertIn("version coupling", adr.negative_consequences)
        self.assertIn("Good, because readable assertions", adr.consequences)

    def test_import_standard_madr_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "adr.md"
            p.write_text(STANDARD_ADR, encoding="utf-8")
            trial = import_adr_file(p, trial_id="adr-std")
            self.assertEqual(trial.proposition, "Use Plain JUnit5 for advanced test assertions")
            arg = trial.arguments["adr-std-A1"]
            self.assertIn('Chosen option: "Plain JUnit5"', arg.claim)
            self.assertEqual(len(arg.premises), 1)
            self.assertIn("How to write readable test assertions?", arg.premises[0].statement)

    def test_standard_madr_import_creates_counterarguments(self) -> None:
        adr = parse_adr(STANDARD_ADR)
        trial = adr_to_trial(adr, trial_id="adr-std")
        con_args = [a for a in trial.arguments.values() if a.stance == "con"]
        self.assertEqual(len(con_args), 3)
        claims = [a.claim for a in con_args]
        self.assertNotIn("Plain JUnit5", claims)
        self.assertIn("Hamcrest", claims)
        self.assertIn("version coupling", claims)
        self.assertIn("few extensions", claims)


REJECTED_OPTION_ADR = """# Use JUnit5 for advanced test assertions

## Context and Problem Statement

How to choose a test framework?

## Considered Options

* TestNG
* JUnit5

## Decision Outcome

Chosen option: "JUnit5", because it is a standard framework

## Pros and Cons of the Options

### TestNG

* Bad, because smaller community

### JUnit5

* Good, because standard
* Bad, because version coupling
"""


class TestRejectedOptionConsequences(unittest.TestCase):
    def test_parse_drops_consequences_listed_under_rejected_option(self) -> None:
        adr = parse_adr(REJECTED_OPTION_ADR)
        self.assertNotIn("smaller community", adr.negative_consequences)
        self.assertNotIn("smaller community", adr.consequences)
        self.assertIn("version coupling", adr.negative_consequences)
        self.assertIn("standard", adr.positive_consequences)

    def test_import_keeps_chosen_option_out_and_drops_rejected_option_con(self) -> None:
        adr = parse_adr(REJECTED_OPTION_ADR)
        trial = adr_to_trial(adr, trial_id="adr-rej")
        con_args = [a for a in trial.arguments.values() if a.stance == "con"]
        claims = [a.claim for a in con_args]
        self.assertNotIn("JUnit5", claims)
        self.assertNotIn("smaller community", claims)
        self.assertIn("TestNG", claims)
        self.assertIn("version coupling", claims)


if __name__ == "__main__":
    unittest.main()
