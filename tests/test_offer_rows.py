from __future__ import annotations

import copy
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kerdoios.__main__ import main
from kerdoios.offer_rows import OfferRowError, load_rows, to_resource_offer, validate_row
from kerdoios.yaml_subset import YamlSubsetError, loads

FIXTURES = ROOT / "tests" / "fixtures" / "offers"
GROQ = FIXTURES / "a" / "groq-gpt-oss-120b.yaml"


def _groq() -> dict:
    return loads(GROQ.read_text())


def _errors(row: dict, rel: str = "a/groq-gpt-oss-120b.yaml") -> list[str]:
    return validate_row(row, rel_path=rel)


class YamlSubsetTests(unittest.TestCase):
    def test_parses_nested_mappings_lists_and_scalars(self) -> None:
        doc = loads(
            "a: 1\n"
            "b: 2.5\n"
            "c: true\n"
            "d: null\n"
            "e: \"x: y # not a comment\"\n"
            "f: plain words  # trailing comment\n"
            "g: [one, \"two\", 3]\n"
            "h:\n"
            "  - name: n\n"
            "    value: unknown\n"
            "  - just-a-scalar\n"
            "i:\n"
            "  j: 'it''s'\n"
            "k: []\n"
        )
        self.assertEqual(
            doc,
            {
                "a": 1,
                "b": 2.5,
                "c": True,
                "d": None,
                "e": "x: y # not a comment",
                "f": "plain words",
                "g": ["one", "two", 3],
                "h": [{"name": "n", "value": "unknown"}, "just-a-scalar"],
                "i": {"j": "it's"},
                "k": [],
            },
        )

    def test_rejects_yaml_outside_the_subset(self) -> None:
        for bad in (
            "a:\n\t- x\n",  # tab indent
            "a: &anchor 1\n",
            "a: *anchor\n",
            "a: !!str 1\n",
            "a: {b: 1}\n",
            "a: |\n  block\n",
            "a: 1\na: 2\n",  # duplicate key
            "a: b: c\n",  # ambiguous plain scalar
        ):
            with self.subTest(bad=bad), self.assertRaises(YamlSubsetError):
                loads(bad)


class FixtureRowsTests(unittest.TestCase):
    def test_every_fixture_row_is_valid(self) -> None:
        rows = load_rows(FIXTURES)
        self.assertEqual(
            sorted(r.row_id for r in rows),
            ["claude-max-lane-1", "groot", "groq-gpt-oss-120b", "idea-row", "openai-promo-credits"],
        )

    def test_invalid_directory_reports_every_bad_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "a").mkdir()
            (Path(tmp) / "a" / "x.yaml").write_text("id: x\nclass: A\n")
            (Path(tmp) / "a" / "y.yaml").write_text("id: [\n")
            with self.assertRaises(OfferRowError) as ctx:
                load_rows(Path(tmp))
            text = str(ctx.exception)
            self.assertIn("a/x.yaml", text)
            self.assertIn("a/y.yaml", text)


class RowRuleTests(unittest.TestCase):
    def assertRejected(self, row: dict, needle: str, rel: str = "a/groq-gpt-oss-120b.yaml") -> None:
        errors = _errors(row, rel)
        self.assertTrue(any(needle in e for e in errors), msg=f"{needle!r} not in {errors}")

    def test_valid_row_has_no_errors(self) -> None:
        self.assertEqual(_errors(_groq()), [])

    def test_unknown_top_level_key_is_rejected_so_capability_is_not_copied(self) -> None:
        row = _groq()
        row["context_window"] = 131072
        self.assertRejected(row, "unknown key 'context_window'")

    def test_id_must_match_filename_and_folder_must_match_class(self) -> None:
        self.assertRejected(_groq(), "id 'groq-gpt-oss-120b' != filename", rel="a/other.yaml")
        self.assertRejected(_groq(), "folder 'b' != class 'A'", rel="b/groq-gpt-oss-120b.yaml")

    def test_kind_must_belong_to_class(self) -> None:
        row = _groq()
        row["kind"] = "B2"
        self.assertRejected(row, "kind 'B2' is not in class A")

    def test_every_row_needs_evidence_with_a_source_and_date(self) -> None:
        row = _groq()
        row["evidence"] = []
        self.assertRejected(row, "evidence: at least one")
        row = _groq()
        del row["evidence"][0]["url"]
        self.assertRejected(row, "needs url or command")
        row = _groq()
        row["evidence"][0]["verified_at"] = "last week"
        self.assertRejected(row, "verified_at must be YYYY-MM-DD")

    def test_researched_and_later_need_limits_but_unknown_is_allowed(self) -> None:
        row = _groq()
        del row["limits"]
        self.assertRejected(row, "limits: required at status 'in_use'")
        row = _groq()
        for lim in row["limits"]:
            lim["value"] = "unknown"
        self.assertEqual(_errors(row), [])

    def test_limit_must_say_whether_it_is_perishable(self) -> None:
        row = _groq()
        del row["limits"][0]["perishable"]
        self.assertRejected(row, "limits[0].perishable: required")

    def test_limit_value_cannot_be_a_guess_shaped_string(self) -> None:
        row = _groq()
        row["limits"][0]["value"] = "about 1000"
        self.assertRejected(row, "limits[0].value: number or 'unknown'")

    def test_window_and_reset_are_closed_sets(self) -> None:
        row = _groq()
        row["limits"][0]["window"] = "fortnight"
        self.assertRejected(row, "limits[0].window")
        row = _groq()
        row["limits"][0]["reset"] = "sometimes"
        self.assertRejected(row, "limits[0].reset")

    def test_anchored_reset_needs_reset_at(self) -> None:
        row = _groq()
        row["limits"][0]["reset"] = "anchored"
        self.assertRejected(row, "limits[0].reset_at: required when reset is anchored")

    def test_terms_are_recorded_before_claiming(self) -> None:
        row = _groq()
        del row["terms"]
        self.assertRejected(row, "terms: required at status 'in_use'")
        row = _groq()
        row["terms"]["flags"] = ["vibes"]
        self.assertRejected(row, "terms.flags: unknown flag 'vibes'")

    def test_secret_is_a_bws_key_name_never_a_value(self) -> None:
        row = _groq()
        row["secret"] = "gsk_live_abcdef0123456789"
        self.assertRejected(row, "secret: must be a bws key NAME")
        row = _groq()
        del row["secret"]
        self.assertRejected(row, "secret: required for api access at status 'in_use'")

    def test_account_is_a_label_not_an_email(self) -> None:
        row = _groq()
        row["account"] = "someone@example.com"
        self.assertRejected(row, "account: a label, not an email")

    def test_wired_and_later_name_where_it_executes(self) -> None:
        row = _groq()
        del row["wired_into"]
        self.assertRejected(row, "wired_into: required at status 'in_use'")

    def test_metered_and_later_need_a_real_meter(self) -> None:
        row = _groq()
        row["meter"] = {"kind": "none"}
        self.assertRejected(row, "meter: kind 'none' cannot be at status 'in_use'")
        row = _groq()
        row["meter"] = {"kind": "burn_pace"}
        self.assertRejected(row, "meter.lane: required for burn_pace")

    def test_capability_points_at_a_semantic_router_catalog_row(self) -> None:
        row = _groq()
        row["capability"] = "gpt-oss-120b, 131k context"
        self.assertRejected(row, "capability: must be semantic-router:<provider>#<model>")

    def test_app_and_browser_access_must_state_automation_cost(self) -> None:
        row = _groq()
        row["access"] = "app_on_device"
        del row["secret"]
        self.assertRejected(row, "automation: required for access 'app_on_device'")

    def test_status_is_a_closed_lifecycle(self) -> None:
        row = _groq()
        row["status"] = "maybe"
        self.assertRejected(row, "status: 'maybe' not in")

    def test_blocked_names_one_step_and_whose_gate(self) -> None:
        row = _groq()
        row["status"] = "blocked"
        self.assertRejected(row, "blocked: required when status is blocked")
        row["blocked"] = {"step": "claim", "gate": "agent", "reason_kind": "card", "why": "card on file"}
        self.assertRejected(row, "blocked.gate: money/card/phone is Kevin's gate")
        row["blocked"] = {"step": "claim", "gate": "kevin", "reason_kind": "card", "why": "card on file"}
        self.assertRejected(row, "blocked.ask: required when the gate is kevin")
        row["blocked"]["ask"] = "Add a card, or say skip."
        self.assertEqual(_errors(row), [])

    def test_dead_rows_say_why(self) -> None:
        row = _groq()
        row["status"] = "dead"
        self.assertRejected(row, "dead_reason: required when status is dead")

    def test_one_time_credits_need_an_expiry(self) -> None:
        row = _groq()
        row["kind"] = "A4"
        self.assertRejected(row, "expires: required for kind A4")


class ToResourceOfferTests(unittest.TestCase):
    def test_row_becomes_a_resource_offer_with_typed_quota_constraints(self) -> None:
        facts = {r.row_id: r for r in load_rows(FIXTURES)}
        offer = to_resource_offer(facts["groq-gpt-oss-120b"])
        self.assertEqual(offer.id, "ledger:groq-gpt-oss-120b")
        self.assertEqual(offer.provider, "groq")
        self.assertEqual(offer.model, "openai/gpt-oss-120b")
        self.assertEqual(offer.resource_type, "llm")
        self.assertEqual(offer.source, "ledger:a/groq-gpt-oss-120b.yaml")
        self.assertIs(offer.facts, facts["groq-gpt-oss-120b"])
        rpd = next(q for q in offer.facts.limits if q.name == "rpd")
        self.assertEqual((rpd.limit, rpd.unit, rpd.window, rpd.reset, rpd.perishable), (1000.0, "requests", "day", "fixed_utc", True))
        self.assertEqual(offer.facts.unknown_limits, ("tpm",))
        # A ledger row is not proof of a free price: unknown stays unknown.
        self.assertIsNone(offer.economics.input_token_price)

    def test_class_picks_resource_type_and_owned_hardware_is_local(self) -> None:
        facts = {r.row_id: r for r in load_rows(FIXTURES)}
        groot = to_resource_offer(facts["groot"])
        self.assertEqual(groot.resource_type, "cpu")
        self.assertTrue(groot.local)
        self.assertEqual(groot.privacy_ok, ("local_only",))

    def test_usable_is_metered_or_in_use_only(self) -> None:
        facts = {r.row_id: r for r in load_rows(FIXTURES)}
        self.assertTrue(facts["groq-gpt-oss-120b"].usable)
        self.assertTrue(facts["claude-max-lane-1"].usable)
        self.assertFalse(facts["openai-promo-credits"].usable)
        self.assertFalse(facts["idea-row"].usable)


class RowsCliTests(unittest.TestCase):
    def test_rows_validate_exits_zero_on_fixtures(self) -> None:
        out = io.StringIO()
        with redirect_stdout(out):
            code = main(["rows", "validate", str(FIXTURES)])
        self.assertEqual(code, 0)
        self.assertIn("5 rows valid", out.getvalue())

    def test_rows_validate_exits_one_and_names_the_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad = copy.deepcopy(GROQ.read_text()).replace("status: in_use", "status: maybe")
            (Path(tmp) / "a").mkdir()
            (Path(tmp) / "a" / "groq-gpt-oss-120b.yaml").write_text(bad)
            err = io.StringIO()
            with redirect_stderr(err), redirect_stdout(io.StringIO()):
                code = main(["rows", "validate", tmp])
        self.assertEqual(code, 1)
        self.assertIn("a/groq-gpt-oss-120b.yaml: status: 'maybe' not in", err.getvalue())


if __name__ == "__main__":
    unittest.main()
