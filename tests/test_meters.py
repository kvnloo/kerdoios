from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from kerdoios.meters import (
    MeterReading,
    read_burn_pace,
    read_meter,
    read_rate_limit_headers,
    read_receipts,
)
from kerdoios.offer_rows import load_rows
from kerdoios.quota.ledger import QuotaLedger
from kerdoios.quota.model import QuotaDimension, QuotaState
from kerdoios.rows_export import export_rows
from kerdoios.types import Evidence, Meter, OfferFacts, QuotaConstraint

FIXTURES = Path(__file__).parent / "fixtures" / "offers"
NOW_DT = datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc)
NOW_TS = NOW_DT.timestamp()


def _burn_pace_row(row_id: str, lane: str, *, ref: str | None = None, limit_name: str = "weekly") -> OfferFacts:
    return OfferFacts(
        row_id=row_id,
        offer_class="A",
        kind="A1",
        provider="anthropic" if lane.startswith("claude") else "openai",
        resource=f"{lane}-sub",
        status="metered",
        evidence=(Evidence(quote="fixture", verified_at="2026-12-01", command="fixture"),),
        limits=(
            QuotaConstraint(
                name=limit_name,
                limit=100.0 if ref is None else 2.0,
                unit="pct" if ref is None else "requests",
                window="week",
                reset="anchored",
                perishable=True,
            ),
        ),
        meter=Meter(kind="burn_pace", lane=lane, ref=ref),
    )


def _groq_row(*, meter_kind: str = "rate_limit_headers") -> OfferFacts:
    return OfferFacts(
        row_id="groq-gpt-oss-120b",
        offer_class="A",
        kind="A2",
        provider="groq",
        resource="openai/gpt-oss-120b",
        status="in_use",
        evidence=(Evidence(quote="fixture", verified_at="2026-12-01", url="https://console.groq.com/docs/rate-limits"),),
        limits=(
            QuotaConstraint(name="rpd", limit=1000, unit="requests", window="day", reset="fixed_utc", perishable=True),
            QuotaConstraint(name="tpd", limit=200000, unit="tokens", window="day", reset="fixed_utc", perishable=True),
        ),
        unknown_limits=("tpm",),
        meter=Meter(kind=meter_kind),
    )


class BurnPaceMeterTests(unittest.TestCase):
    def _sample_live(self, *, refreshed_at: str = "2026-12-01T11:50:00+00:00") -> dict:
        return {
            "refreshed_at": refreshed_at,
            "lanes_at": "2026-12-01T11:45:00+00:00",
            "lanes": {
                "claude": {"weekly_used_pct": 37.0, "hours_to_reset": 49.1, "band": "under-burn", "max_workflow_agents": 12, "pace_ratio": 0.65},
                "claude2": {"weekly_used_pct": 100.0, "hours_to_reset": 7.5, "band": "hard-stop", "max_workflow_agents": 0, "pace_ratio": None},
                "claude3": {"weekly_used_pct": 83.0, "hours_to_reset": 23.0, "band": "caution", "max_workflow_agents": 4, "pace_ratio": 0.91},
                "codex": {"weekly_used_pct": 42.0, "hours_to_reset": 120.0, "band": "caution", "max_workflow_agents": 4, "pace_ratio": 0.57},
            },
            "codex_resets": [
                {"expires_ts": NOW_TS - 3600, "status": "available"},
                {"expires_ts": NOW_TS + 7200, "status": "available"},
                {"expires_at": "2026-12-02T12:00:00Z", "status": "available"},
                {"expires_ts": NOW_TS + 9999, "status": "used"},
            ],
        }

    def test_reads_four_lanes_and_codex_resets(self) -> None:
        with TemporaryDirectory() as tmp:
            live_path = Path(tmp) / "live.json"
            live_path.write_text(json.dumps(self._sample_live()), encoding="utf-8")

            lanes_at_ts = datetime(2026, 12, 1, 11, 45, 0, tzinfo=timezone.utc).timestamp()
            for lane, expected_rem, expected_band in (
                ("claude", 63.0, "under-burn"),
                ("claude2", 0.0, "hard-stop"),
                ("claude3", 17.0, "caution"),
                ("codex", 58.0, "caution"),
            ):
                reading = read_burn_pace(_burn_pace_row(f"{lane}-row", lane), now=NOW_TS, live_path=live_path)
                self.assertIsInstance(reading, MeterReading)
                dim = reading.dimensions["weekly"]
                self.assertEqual(dim.limit, 100.0)
                self.assertAlmostEqual(dim.remaining, expected_rem, places=3)
                self.assertEqual(dim.source, "account_observed")
                self.assertEqual(reading.extras["band"], expected_band)
                self.assertIn("max_workflow_agents", reading.extras)

            claude_reading = read_burn_pace(_burn_pace_row("claude-row", "claude"), now=NOW_TS, live_path=live_path)
            self.assertAlmostEqual(claude_reading.dimensions["weekly"].reset_at, lanes_at_ts + 49.1 * 3600.0, places=2)
            self.assertAlmostEqual(claude_reading.extras["pace_ratio"], 0.65, places=3)

            resets_reading = read_burn_pace(
                _burn_pace_row("codex-resets-row", "codex", ref="codex_resets", limit_name="resets"),
                now=NOW_TS,
                live_path=live_path,
            )
            self.assertEqual(resets_reading.dimensions["resets"].remaining, 2.0)
            self.assertEqual(resets_reading.dimensions["resets"].source, "account_observed")
            self.assertAlmostEqual(resets_reading.dimensions["resets"].reset_at, NOW_TS + 7200, places=2)

    def test_stale_live_json_over_30_min_returns_unknown(self) -> None:
        stale = self._sample_live(refreshed_at="2026-12-01T11:20:00+00:00")
        reading = read_burn_pace(_burn_pace_row("claude-row", "claude"), now=NOW_TS, live_doc=stale)
        dim = reading.dimensions["weekly"]
        self.assertEqual(dim.source, "unknown")
        self.assertIsNone(dim.remaining)

    def test_missing_file_missing_lane_and_bad_json_never_raise(self) -> None:
        with TemporaryDirectory() as tmp:
            missing = Path(tmp) / "does-not-exist.json"
            r_missing = read_burn_pace(_burn_pace_row("claude-row", "claude"), now=NOW_TS, live_path=missing)
            self.assertEqual(r_missing.dimensions["weekly"].source, "unknown")
            self.assertIsNone(r_missing.dimensions["weekly"].remaining)

            bad = Path(tmp) / "bad.json"
            bad.write_text("{not-json", encoding="utf-8")
            r_bad = read_burn_pace(_burn_pace_row("claude-row", "claude"), now=NOW_TS, live_path=bad)
            self.assertEqual(r_bad.dimensions["weekly"].source, "unknown")
            self.assertIsNone(r_bad.dimensions["weekly"].remaining)

            r_lane = read_burn_pace(_burn_pace_row("ghost-row", "ghost"), now=NOW_TS, live_doc=self._sample_live())
            self.assertEqual(r_lane.dimensions["weekly"].source, "unknown")
            self.assertIsNone(r_lane.dimensions["weekly"].remaining)


class RateLimitHeadersAndReceiptsTests(unittest.TestCase):
    def test_rate_limit_headers_keeps_windows_separate_and_fills_unknown_limit(self) -> None:
        with TemporaryDirectory() as tmp:
            ledger_path = Path(tmp) / "quota_ledger.json"
            ledger = QuotaLedger(ledger_path)
            ledger.record(
                QuotaState(
                    provider="groq",
                    model="openai/gpt-oss-120b",
                    observed_at=NOW_TS - 30.0,
                    dimensions={
                        "rpd": QuotaDimension(limit=1000, remaining=640, reset_at=NOW_TS + 43200, source="provider_header"),
                        "tpm": QuotaDimension(limit=8000, remaining=5100, reset_at=NOW_TS + 45, source="provider_header"),
                    },
                ),
                now=NOW_TS - 30.0,
            )

            row = _groq_row(meter_kind="rate_limit_headers")
            reading = read_rate_limit_headers(row, now=NOW_TS, ledger_path=ledger_path)
            self.assertEqual(reading.dimensions["rpd"].remaining, 640)
            self.assertEqual(reading.dimensions["rpd"].source, "provider_header")
            self.assertEqual(reading.dimensions["tpm"].limit, 8000)
            self.assertEqual(reading.dimensions["tpm"].remaining, 5100)
            self.assertEqual(reading.dimensions["tpm"].source, "provider_header")
            self.assertEqual(reading.dimensions["tpd"].source, "unknown")
            self.assertIsNone(reading.dimensions["tpd"].remaining)

            report = export_rows([row], FIXTURES, NOW_DT, ledger_path=ledger_path)
            limits = {item["name"]: item for item in report["rows"][0]["limits"]}
            self.assertEqual(limits["rpd"]["remaining"], 640)
            self.assertEqual(limits["rpd"]["remaining_source"], "provider_header")
            self.assertEqual(limits["tpm"]["limit"], 8000)
            self.assertEqual(limits["tpm"]["remaining"], 5100)
            self.assertEqual(limits["tpm"]["remaining_source"], "provider_header")
            self.assertIsNone(limits["tpd"]["remaining"])
            self.assertEqual(limits["tpd"]["remaining_source"], "unknown")

    def test_receipts_reconstruct_today_only_and_exclude_yesterday(self) -> None:
        utc_midnight = datetime(2026, 12, 1, 0, 0, 0, tzinfo=timezone.utc).timestamp()
        with TemporaryDirectory() as tmp:
            receipts_path = Path(tmp) / "receipts.jsonl"
            lines = [
                json.dumps({"provider": "groq", "model": "openai/gpt-oss-120b", "prompt_tokens": 9000, "completion_tokens": 1000, "start": utc_midnight - 60}),
                json.dumps({"provider": "groq", "model": "openai/gpt-oss-120b", "prompt_tokens": 1200, "completion_tokens": 300, "start": utc_midnight + 3600}),
                json.dumps({"provider": "groq", "model": "openai/gpt-oss-120b", "prompt_tokens": 2000, "completion_tokens": 500, "start": utc_midnight + 7200}),
                json.dumps({"provider": "cerebras", "model": "other", "prompt_tokens": 5000, "completion_tokens": 500, "start": utc_midnight + 7200}),
            ]
            receipts_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

            row = _groq_row(meter_kind="receipts")
            reading = read_receipts(row, now=NOW_TS, receipts_path=receipts_path)
            self.assertEqual(reading.dimensions["rpd"].remaining, 998.0)
            self.assertEqual(reading.dimensions["rpd"].source, "locally_reconstructed")
            self.assertEqual(reading.dimensions["tpd"].remaining, 196000.0)
            self.assertEqual(reading.dimensions["tpd"].source, "locally_reconstructed")
            self.assertEqual(reading.dimensions["tpm"].source, "unknown")
            self.assertIsNone(reading.dimensions["tpm"].remaining)

            report = export_rows([row], FIXTURES, NOW_DT, receipts_path=receipts_path)
            limits = {item["name"]: item for item in report["rows"][0]["limits"]}
            self.assertEqual(limits["rpd"]["remaining"], 998.0)
            self.assertEqual(limits["rpd"]["remaining_source"], "locally_reconstructed")
            self.assertEqual(limits["tpd"]["remaining"], 196000.0)
            self.assertEqual(limits["tpd"]["remaining_source"], "locally_reconstructed")
            self.assertIsNone(limits["tpm"]["remaining"])

    def test_rows_export_with_live_and_ledger_shows_provenance(self) -> None:
        with TemporaryDirectory() as tmp:
            live_path = Path(tmp) / "live.json"
            live_path.write_text(
                json.dumps(
                    {
                        "refreshed_at": "2026-12-01T11:55:00Z",
                        "lanes_at": "2026-12-01T11:55:00Z",
                        "lanes": {
                            "claude": {"weekly_used_pct": 25.0, "hours_to_reset": 40.0, "band": "under-burn", "max_workflow_agents": 10, "pace_ratio": 0.5}
                        },
                    }
                ),
                encoding="utf-8",
            )
            ledger_path = Path(tmp) / "quota_ledger.json"
            QuotaLedger(ledger_path).record(
                QuotaState(
                    provider="groq",
                    model="openai/gpt-oss-120b",
                    observed_at=NOW_TS - 10.0,
                    dimensions={"rpd": QuotaDimension(limit=1000, remaining=777, source="provider_header")},
                ),
                now=NOW_TS - 10.0,
            )
            rows = load_rows(FIXTURES)
            report = export_rows(rows, FIXTURES, NOW_DT, live_path=live_path, ledger_path=ledger_path)
            by_id = {r["id"]: r for r in report["rows"]}
            self.assertEqual(by_id["claude-max-lane-1"]["limits"][0]["remaining"], 75.0)
            self.assertEqual(by_id["claude-max-lane-1"]["limits"][0]["remaining_source"], "account_observed")
            self.assertEqual(by_id["claude-max-lane-1"]["meter_extras"]["band"], "under-burn")
            groq_limits = {d["name"]: d for d in by_id["groq-gpt-oss-120b"]["limits"]}
            self.assertEqual(groq_limits["rpd"]["remaining"], 777)
            self.assertEqual(groq_limits["rpd"]["remaining_source"], "provider_header")

    def test_read_meter_manual_and_none_return_unknown(self) -> None:
        rows = {r.row_id: r for r in load_rows(FIXTURES)}
        groot_reading = read_meter(rows["groot"], now=NOW_TS)
        self.assertEqual(groot_reading.dimensions["idle_hours"].source, "unknown")
        self.assertIsNone(groot_reading.dimensions["idle_hours"].remaining)

    def test_cli_rows_export_with_meters_prints_remaining_and_provenance(self) -> None:
        import io
        from contextlib import redirect_stdout
        from kerdoios.__main__ import main

        with TemporaryDirectory() as tmp:
            live_path = Path(tmp) / "live.json"
            now_iso = datetime.now(timezone.utc).isoformat()
            live_path.write_text(
                json.dumps(
                    {
                        "refreshed_at": now_iso,
                        "lanes_at": now_iso,
                        "lanes": {"claude": {"weekly_used_pct": 30.0, "hours_to_reset": 20.0, "band": "under-burn", "max_workflow_agents": 8, "pace_ratio": 0.4}},
                    }
                ),
                encoding="utf-8",
            )
            out_path = Path(tmp) / "offers.json"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["rows", "export", str(FIXTURES), "--out", str(out_path), "--with-meters", "--live-json", str(live_path)])
            self.assertEqual(rc, 0)
            self.assertIn("claude-max-lane-1: weekly=70 (account_observed)", buf.getvalue())
            exported = json.loads(out_path.read_text(encoding="utf-8"))
            by_id = {r["id"]: r for r in exported["rows"]}
            self.assertEqual(by_id["claude-max-lane-1"]["limits"][0]["remaining"], 70.0)


if __name__ == "__main__":
    unittest.main()
