"""--rows DIR on inventory/plan/explain (#76). Offline: discovery is stubbed, no keys."""

from __future__ import annotations

import io
import json
import shutil
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from kerdoios.__main__ import main
from kerdoios.offer_rows import OfferRowError
from kerdoios.providers.free import is_free
from kerdoios.quota.ledger import QuotaLedger
from kerdoios.quota.model import QuotaDimension, QuotaState
from kerdoios.rows_merge import merge_rows
from kerdoios.types import CapabilityProfile, Capacity, Economics, ResourceOffer, Telemetry

FX = Path(__file__).parent / "fixtures"
ROWS = FX / "offers"
UNPLANNED = FX / "offers_unplanned"
NOW = datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc)
MODEL = "openai/gpt-oss-120b"


def _groq(**econ) -> ResourceOffer:
    return ResourceOffer(
        id="groq/gpt-oss", provider="groq", resource_type="llm", model=MODEL, local=False,
        capabilities=CapabilityProfile(reasoning=0.8, coding=0.8, tool_use=0.9),
        capacity=Capacity(concurrency=4, context_window=128_000),
        economics=Economics(**econ), telemetry=Telemetry(), tools=("*",), source="groq:catalog",
    )


def _run(argv, offers=None):
    out, err = io.StringIO(), io.StringIO()
    with patch("kerdoios.__main__.discover_all", return_value=list(offers or [])) as disc:
        with redirect_stdout(out), redirect_stderr(err):
            code = main(argv)
    return code, out.getvalue(), err.getvalue(), disc


def _ledger(tmp: str, **dims: QuotaDimension) -> Path:
    path = Path(tmp) / "quota_ledger.json"
    now = time.time()
    QuotaLedger(path).record(QuotaState(provider="groq", model=MODEL, observed_at=now, dimensions=dims), now=now)
    return path


class LegacyOutputUnchanged(unittest.TestCase):
    """Goldens were captured from origin/main before --rows existed."""

    def test_default_commands_are_byte_identical(self) -> None:
        for argv, golden in (
            (["inventory"], "golden_inventory_default.json"),
            (["plan", "--workers", "8", "--mode", "cheap"], "golden_plan_default.json"),
            (["explain", "--workers", "8", "--mode", "cheap"], "golden_explain_default.txt"),
        ):
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(main(argv), 0)
            self.assertEqual(out.getvalue(), (FX / golden).read_text(), argv)

    def test_free_without_rows_passes_discovery_through_untouched(self) -> None:
        offers = [_groq()]
        code, out, _, disc = _run(["inventory", "--free"], offers)
        self.assertEqual(code, 0)
        self.assertNotIn('"row"', out)
        disc.assert_called_once()


class Enrichment(unittest.TestCase):
    def test_free_rows_lists_groq_once_with_facts(self) -> None:
        code, out, _, _ = _run(["inventory", "--free", "--rows", str(ROWS)], [_groq()])
        self.assertEqual(code, 0)
        rows = [r for r in json.loads(out) if r["provider"] == "groq"]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["row"]["id"], "groq-gpt-oss-120b")
        self.assertEqual(rows[0]["row"]["account"], "acct-a")
        self.assertIn({"name": "rpd", "limit": 1000.0, "unit": "requests", "window": "day", "perishable": True}, rows[0]["row"]["limits"])

    def test_row_never_makes_a_price_free(self) -> None:
        merged = merge_rows([_groq()], ROWS, NOW)
        offer = merged.offers[0]
        self.assertIsNotNone(offer.facts)
        self.assertFalse(is_free(offer))
        self.assertEqual(offer.economics.remaining_free_quota, 0.0)
        self.assertIsNone(offer.economics.input_token_price)

    def test_perishable_reset_horizon_feeds_urgency(self) -> None:
        offer = merge_rows([_groq()], ROWS, NOW).offers[0]
        self.assertEqual(offer.economics.seconds_until_quota_reset, 12 * 3600)

    def test_adapter_horizon_is_not_overwritten(self) -> None:
        offer = merge_rows([_groq(seconds_until_quota_reset=99.0)], ROWS, NOW).offers[0]
        self.assertEqual(offer.economics.seconds_until_quota_reset, 99.0)

    def test_unmatched_row_without_measured_capacity_is_not_invented(self) -> None:
        merged = merge_rows([], ROWS, NOW)
        self.assertEqual(merged.offers, [])
        self.assertTrue(any("no adapter offer" in n for n in merged.notes))

    def test_non_inference_and_subscription_rows_never_become_offers(self) -> None:
        merged = merge_rows([], ROWS, NOW)  # claude-max A1 metered, <private:host-name> B1 in_use
        self.assertEqual(merged.offers, [])
        self.assertTrue(any(n.startswith("claude-max-lane-1") for n in merged.notes))
        self.assertTrue(any(n.startswith("<private:host-name>") for n in merged.notes))

    def test_rows_alone_do_not_inject_fixture_demo_offers(self) -> None:
        code, out, _, disc = _run(["inventory", "--rows", str(ROWS)])
        self.assertEqual(code, 0)
        self.assertFalse(disc.call_args.kwargs["include_fixture"])
        self.assertEqual(json.loads(out), [])


class FailClosed(unittest.TestCase):
    def test_blocked_and_idea_rows_plan_nothing_free(self) -> None:
        code, out, _, _ = _run(["plan", "--free", "--rows", str(UNPLANNED)], [])
        self.assertEqual(code, 0)
        built = json.loads(out)
        self.assertTrue(built["no_free_capacity"])
        self.assertEqual(built["placements"], [])

    def test_unusable_rows_do_not_enrich_a_matching_offer(self) -> None:
        offers = [_groq()]
        merged = merge_rows(offers, UNPLANNED, NOW)
        self.assertIsNone(merged.offers[0].facts)

    def test_expired_row_is_skipped(self) -> None:
        with TemporaryDirectory() as tmp:
            shutil.copytree(ROWS, Path(tmp) / "o")
            row = Path(tmp) / "o/a/groq-gpt-oss-120b.yaml"
            row.write_text(row.read_text().replace("status: in_use", "status: in_use\nexpires: 2026-11-30"))
            merged = merge_rows([_groq()], Path(tmp) / "o", NOW)
        self.assertIsNone(merged.offers[0].facts)
        self.assertTrue(any("expired" in n for n in merged.notes))

    def test_invalid_rows_dir_exits_1_without_planning(self) -> None:
        with TemporaryDirectory() as tmp:
            (Path(tmp) / "a").mkdir()
            (Path(tmp) / "a" / "bad.yaml").write_text("id: bad\n")
            code, out, err, _ = _run(["plan", "--rows", tmp], [_groq()])
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertIn("bad.yaml", err)

    def test_empty_rows_dir_is_an_error(self) -> None:
        with TemporaryDirectory() as tmp, self.assertRaises(OfferRowError):
            merge_rows([_groq()], Path(tmp), NOW)

    def test_exhausted_meter_drops_the_matching_offer(self) -> None:
        with TemporaryDirectory() as tmp:
            ledger = _ledger(tmp, rpd=QuotaDimension(limit=1000, remaining=0, source="provider_header"))
            merged = merge_rows([_groq()], ROWS, NOW, meter_kwargs=dict(ledger_path=ledger))
        self.assertEqual(merged.offers, [])
        self.assertTrue(any("exhausted" in n for n in merged.notes))

    def test_unmeasured_meter_does_not_become_capacity_or_exhaustion(self) -> None:
        with TemporaryDirectory() as tmp:
            merged = merge_rows([_groq()], ROWS, NOW, meter_kwargs=dict(ledger_path=Path(tmp) / "none.json"))
        offer = merged.offers[0]
        self.assertIsNotNone(offer.facts)
        self.assertIsNone(offer.economics.quota)


class Meters(unittest.TestCase):
    def test_measured_remaining_flows_into_quota_and_free_capacity(self) -> None:
        with TemporaryDirectory() as tmp:
            ledger = _ledger(
                tmp,
                rpd=QuotaDimension(limit=1000, remaining=640, source="provider_header"),
                tpd=QuotaDimension(limit=200000, remaining=150000, source="provider_header"),
            )
            offer = merge_rows([_groq()], ROWS, NOW, meter_kwargs=dict(ledger_path=ledger)).offers[0]
        self.assertEqual(offer.economics.quota.remaining("rpd"), 640)
        self.assertEqual(offer.economics.remaining_free_quota, 150000)
        self.assertTrue(is_free(offer))

    def test_adapter_known_window_wins_over_row_meter(self) -> None:
        adapter = QuotaState(provider="groq", model=MODEL, dimensions={"rpd": QuotaDimension(limit=1000, remaining=7, source="provider_header")})
        with TemporaryDirectory() as tmp:
            ledger = _ledger(tmp, rpd=QuotaDimension(limit=1000, remaining=640, source="provider_header"))
            offer = merge_rows([_groq(quota=adapter)], ROWS, NOW, meter_kwargs=dict(ledger_path=ledger)).offers[0]
        self.assertEqual(offer.economics.quota.remaining("rpd"), 7)

    def test_measured_row_without_adapter_becomes_its_own_offer_once(self) -> None:
        with TemporaryDirectory() as tmp:
            ledger = _ledger(tmp, tpd=QuotaDimension(limit=200000, remaining=1000, source="provider_header"))
            merged = merge_rows([], ROWS, NOW, meter_kwargs=dict(ledger_path=ledger))
        self.assertEqual([o.id for o in merged.offers], ["ledger:groq-gpt-oss-120b"])

    def test_same_model_second_row_does_not_double_capacity(self) -> None:
        with TemporaryDirectory() as tmp:
            shutil.copytree(ROWS, Path(tmp) / "o")
            src = (ROWS / "a/groq-gpt-oss-120b.yaml").read_text().replace("id: groq-gpt-oss-120b", "id: groq-gpt-oss-120b-dup")
            (Path(tmp) / "o/a/groq-gpt-oss-120b-dup.yaml").write_text(src)
            merged = merge_rows([_groq()], Path(tmp) / "o", NOW)
        self.assertEqual(len(merged.offers), 1)
        # Rows load in sorted path order, so the winner is deterministic.
        self.assertEqual(merged.offers[0].facts.row_id, "groq-gpt-oss-120b-dup")
        self.assertTrue(any(n.startswith("groq-gpt-oss-120b:") and "already counted" in n for n in merged.notes))

    def test_cli_rows_meters_exhausted_ledger_removes_offer(self) -> None:
        with TemporaryDirectory() as tmp:
            ledger = _ledger(tmp, rpd=QuotaDimension(limit=1000, remaining=0, source="provider_header"))
            code, out, err, _ = _run(
                ["inventory", "--free", "--rows", str(ROWS), "--rows-meters", "--quota-ledger", str(ledger)], [_groq()]
            )
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out), [])
        self.assertIn("exhausted", err)


class ExplainAndPlan(unittest.TestCase):
    def test_plan_and_explain_use_enriched_offer(self) -> None:
        offers = [_groq(remaining_free_quota=50_000)]
        code, out, _, _ = _run(["plan", "--rows", str(ROWS), "--workers", "2", "--mode", "cheap", "--no-tools"], offers)
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["placements"][0]["offer_id"], "groq/gpt-oss")
        code, text, _, _ = _run(["explain", "--rows", str(ROWS), "--workers", "2", "--mode", "cheap", "--no-tools"], offers)
        self.assertEqual(code, 0)
        self.assertIn("ledger row groq-gpt-oss-120b (in_use, account acct-a)", text)


if __name__ == "__main__":
    unittest.main()
