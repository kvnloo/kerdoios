from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kerdoios.offer_rows import load_rows
from kerdoios.rows_export import export_rows, write_export

FIXTURES = Path(__file__).parent / 'fixtures' / 'offers'
NOW = datetime(2026, 12, 1, tzinfo=timezone.utc)


class RowsExportTests(unittest.TestCase):
    def test_capacity_and_unknown_are_separate(self):
        report = export_rows(load_rows(FIXTURES), FIXTURES, NOW)
        self.assertEqual(len(report['rows']), 5)
        self.assertEqual(sum(row['usable'] for row in report['rows']), 3)
        self.assertEqual(report['backlog'], {'blocked': 1, 'idea': 1})
        self.assertEqual(report['capacity_per_day'], {'requests': 1000, 'tokens': 200000, 'pct': 100 / 7})
        for row in report['rows']:
            for limit in row['limits']:
                self.assertIsNone(limit['remaining'])
                self.assertEqual(limit['remaining_source'], 'unknown')

    def test_write_failure_preserves_previous_document(self):
        report = export_rows(load_rows(FIXTURES), FIXTURES, NOW)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'report.json'
            path.write_text('old')
            with patch('kerdoios.quota.ledger.os.fsync', side_effect=OSError('disk full')):
                with self.assertRaises(OSError):
                    write_export(report, path)
            self.assertEqual(path.read_text(), 'old')
            self.assertEqual(list(Path(tmp).iterdir()), [path])
            write_export(report, path)
            self.assertEqual(json.loads(path.read_text()), report)

    def test_offer_rows_v1_contract_fixture_does_not_drift(self):
        contract_path = Path(__file__).parent / 'fixtures' / 'offer_rows.v1.json'
        self.assertTrue(contract_path.is_file(), 'missing contract fixture tests/fixtures/offer_rows.v1.json')
        expected = export_rows(load_rows(FIXTURES), Path('tests/fixtures/offers'), NOW)
        actual = json.loads(contract_path.read_text(encoding='utf-8'))
        self.assertEqual(actual, expected)
