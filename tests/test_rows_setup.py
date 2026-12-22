"""Offline inventory checks before a private export is connected to the router."""
from __future__ import annotations

import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

from kerdoios.__main__ import main
from kerdoios.offer_rows import OfferRowError, load_rows


GROQ = (Path(__file__).parent / 'fixtures/offers/a/groq-gpt-oss-120b.yaml').read_text()


class SetupChecks(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.offers = root / 'offers'
        self.row = self.offers / 'a/groq-gpt-oss-120b.yaml'
        self.row.parent.mkdir(parents=True)
        self.row.write_text(GROQ)
        self.catalog = root / 'router'
        self.provider = self.catalog / 'config/catalog/resources/providers/groq.yaml'
        self.provider.parent.mkdir(parents=True)

    def cli(self, action='validate', *args):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(['rows', action, str(self.offers), *args])
        return code, out.getvalue(), err.getvalue()

    def check(self):
        return self.cli('validate', '--catalog', str(self.catalog))

    def test_catalog_optional_missing_provider_and_missing_model(self):
        self.assertEqual(self.cli()[0], 0)
        code, out, err = self.check()
        self.assertEqual((code, out), (1, ''))
        self.assertIn(self.row.name, err)
        self.assertIn('groq.yaml', err)
        self.provider.write_text('models:\n  - id: openai/gpt-oss-20b\n')
        code, out, err = self.check()
        self.assertEqual((code, out), (1, ''))
        self.assertIn(self.row.name, err)
        self.assertIn('openai/gpt-oss-120b', err)

    def test_catalog_id_or_catalog_and_no_row_mutation(self):
        for key in ('id', 'catalog'):
            self.provider.write_text(f'models:\n- {key}: openai/gpt-oss-120b\n')
            self.assertEqual(self.check(), self.cli())
        self.assertEqual(self.row.read_text(), GROQ)

    def test_catalog_unreadable(self):
        for raw in (b'\xff', b'models: not-a-list\n', b'models:\n- id: |\n  block\n'):
            self.provider.write_bytes(raw)
            code, _, err = self.check()
            self.assertEqual(code, 1)
            self.assertIn('catalog: unreadable', err)
            self.assertIn(self.row.name, err)

    def test_duplicate_names_both_files_but_two_accounts_allowed(self):
        other = self.row.with_name('also.yaml')
        text = GROQ.replace('id: groq-gpt-oss-120b', 'id: also')
        other.write_text(text)
        with self.assertRaises(OfferRowError) as raised:
            load_rows(self.offers)
        for name in (self.row.name, other.name):
            self.assertIn(name, str(raised.exception))
        other.write_text(text.replace('acct-a', 'acct-b'))
        self.assertEqual(len(load_rows(self.offers)), 2)

    def test_invalid_calendar_day(self):
        self.row.write_text(GROQ.replace('2026-09-21', '2026-02-30'))
        code, _, err = self.cli()
        self.assertEqual(code, 1)
        self.assertIn('verified_at', err)

    def test_stale_by_newest_evidence_strict_threshold_oldest_first(self):
        from kerdoios.rows_check import stale_rows
        for label, latest in [('abc', '2026-10-01'), ('recent', '2026-10-02')]:
            row = GROQ.replace('id: groq-gpt-oss-120b', f'id: {label}').replace('acct-a', label)
            row += f'\n  - command: check\n    quote: ok\n    verified_at: {latest}\n'
            self.row.with_name(label + '.yaml').write_text(row)
        aged = stale_rows(load_rows(self.offers), days=30, today=date(2026, 11, 1))
        self.assertEqual(aged, [('a/groq-gpt-oss-120b.yaml', 41), ('a/abc.yaml', 31)])

    def test_stale_cli_machine_readable(self):
        self.row.write_text(GROQ.replace('2026-09-21', '2000-01-01'))
        code, out, err = self.cli('stale', '--days', '0')
        self.assertEqual((code, err), (0, ''))
        self.assertRegex(out, r'^a/groq-gpt-oss-120b.yaml \d+\n$')
        self.assertEqual(self.cli('stale', '--days', '999999'), (0, '', ''))
        self.assertNotEqual(self.cli('stale', '--days', '-1')[0], 0)
