"""Regression checks for observable manuscript-verification failures; no TeX needed."""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

sys.dont_write_bytecode = True

spec = importlib.util.spec_from_file_location("verify_paper", Path(__file__).with_name("verify_paper.py"))
verify = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verify)

MAIN = r"""\documentclass[conference, letterpaper]{IEEEtran}
\begin{document}
\input{sections/intro}
\bibliographystyle{IEEEtran}
\bibliography{IEEEabrv,research-library}
\end{document}
"""
BIB = '@article{Known, title={An {IEEE} report}, author={García, Ana}, year=2026, doi={10.1/example}}\n'


class ReportChecks(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="sqbm-report-verifier-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / 'sections').mkdir()
        self.write('main.tex', MAIN)
        self.write('sections/intro.tex', r'A supported claim~\cite{Known}.')
        self.write('IEEEabrv.bib', '@STRING{journal = "IEEE Journal"}\n')
        self.write('research-library.bib', BIB)

    def write(self, name, text):
        p = self.root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding='utf-8')
        return p

    def check(self, source_only=True, build=False):
        return verify.check_report(self.root, source_only=source_only, build=build)

    def fails(self, fragment, **kwargs):
        result = self.check(**kwargs)
        self.assertTrue(any(fragment.lower() in e.lower() for e in result['errors']), result)

    def built(self):
        self.write('build/main/main.pdf', '%PDF-1.4\nfixture\n')
        self.write('build/main/main.log', 'Output written on build/main/main.pdf\n')
        self.write('build/main/main.blg', 'This is BibTeX\n')
        self.write('build/main/main.bbl', r'\bibitem{Known} A reference')

    def test_valid_active_report(self):
        self.assertEqual(self.check()['errors'], [])
        self.assertIn('source-only', self.check()['build'])

    def test_missing_directory(self):
        result = verify.check_report(self.root / 'absent', source_only=True)
        self.assertTrue(result['errors'])

    def test_empty_directory_cannot_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertTrue(verify.check_report(Path(directory), source_only=True)['errors'])

    def test_empty_entry(self):
        self.write('main.tex', '% comments only\n')
        self.fails('Empty source')

    def test_missing_included_source(self):
        (self.root / 'sections/intro.tex').unlink()
        self.fails('Missing input')

    def test_dynamic_and_unbraced_inputs_fail_closed(self):
        for value in [r'\input\sectionname', r'\input{\sectionname}', r'\input{\path{intro}}']:
            with self.subTest(value=value):
                self.write('main.tex', MAIN.replace(r'\input{sections/intro}', value))
                self.assertTrue(self.check()['errors'])

    def test_input_cycle(self):
        self.write('sections/intro.tex', r'\input{main.tex}')
        self.fails('Cyclic')

    def test_path_escape(self):
        self.write('main.tex', MAIN.replace('sections/intro', '../main'))
        self.fails('escapes')

    def test_archive_and_build_sources_are_not_active(self):
        self.write('archive/old.tex', r'\cite{Missing} TODO')
        self.write('build/main/junk.tex', r'\cite{Missing} TODO')
        self.assertEqual(self.check()['errors'], [])
        self.assertEqual(len(self.check()['tex_files']), 2)

    def test_unloaded_bibliography_cannot_supply_a_citation(self):
        self.write('sections/intro.tex', r'\cite{Orphan}')
        self.write('unused.bib', '@misc{Orphan,title={Hidden},url={https://example.org}}')
        self.fails('no entry in loaded')

    def test_duplicate_keys_same_file_and_across_bibliographies(self):
        self.write('research-library.bib', BIB + BIB)
        self.fails('Duplicate bibliography key')
        self.write('research-library.bib', BIB)
        self.write('IEEEabrv.bib', BIB)
        self.fails('Duplicate bibliography key across')

    def test_malformed_bibliography_does_not_pass_key_regex(self):
        for text in [BIB[:-2], '@article{Known,title=}', '@article{Known,title={x} year=2026}', '@article{Known,title="unterminated}']:
            with self.subTest(text=text):
                self.write('research-library.bib', text)
                self.assertTrue(self.check()['errors'])

    def test_nested_values_strings_and_concatenation(self):
        self.write('research-library.bib', '@string{prefix="Verified"}\n@article{Known,title=prefix # { {nested} title},year=2026,url={https://example.org}}')
        self.assertEqual(self.check()['errors'], [])

    def test_unused_library_entries_and_nocite_are_not_debts(self):
        self.write('research-library.bib', BIB + '@misc{Unused,title={Library},year=2026}\n')
        self.write('sections/intro.tex', r'\cite{Known}\nocite{*}')
        result = self.check()
        self.assertEqual(result['errors'], [])
        self.assertEqual(result['warnings'], [])

    def test_legitimate_unicode_and_table_emphasis(self):
        self.write('sections/intro.tex', r'García and 李 discuss results~\cite{Known}. \textbf{A}\textbf{B}\textbf{C}\textbf{D}')
        self.assertEqual(self.check()['errors'], [])

    def test_legacy_vendored_abbreviation_encoding(self):
        (self.root / 'IEEEabrv.bib').write_bytes(b'% Garc\xeda\n@string{journal="IEEE"}\n')
        self.assertEqual(self.check()['errors'], [])

    def test_rendered_debt_blocks_but_author_comments_do_not(self):
        self.write('sections/intro.tex', r'\cite{Known} % TODO check author note')
        self.assertEqual(self.check()['errors'], [])
        self.write('sections/intro.tex', r'TODO \cite{Known}')
        self.fails('unresolved rendered marker')

    def test_missing_and_duplicate_labels(self):
        self.write('sections/intro.tex', r'\ref{missing} \cite{Known}')
        self.fails('no active label')
        self.write('sections/intro.tex', r'\label{x}\label{x}\cite{Known}')
        self.fails('Duplicate source labels')

    def test_wrong_class_packages_and_bibliography_order(self):
        for text in [MAIN.replace('IEEEtran}', 'report}', 1), MAIN.replace(r'\begin{document}', r'\usepackage{geometry}\begin{document}'), MAIN.replace('IEEEabrv,research-library', 'research-library,IEEEabrv')]:
            with self.subTest(text=text):
                self.write('main.tex', text)
                self.assertTrue(self.check()['errors'])

    def test_existing_output_is_required_for_acceptance(self):
        self.fails('Missing compiled PDF/log', source_only=False)

    def test_fresh_output_passes_but_stale_output_fails(self):
        self.built()
        self.assertEqual(self.check(source_only=False)['errors'], [])
        old = time.time() - 60
        for suffix in ['pdf', 'log']:
            os.utime(self.root / f'build/main/main.{suffix}', (old, old))
        self.fails('Stale PDF/log', source_only=False)

    def test_recorder_tracks_changed_figures(self):
        self.write('plot.pdf', '%PDF-1.4\nfigure')
        self.built()
        self.write('build/main/main.fls', 'INPUT ./plot.pdf\n')
        future = time.time() + 60
        os.utime(self.root / 'plot.pdf', (future, future))
        self.fails('Stale PDF/log', source_only=False)

    def test_log_citation_error_blocks_existing_pdf(self):
        self.built()
        self.write('build/main/main.log', "LaTeX Warning: Citation `Known' on page 1 undefined\n")
        self.fails('Build log:', source_only=False)

    def test_missing_bibtex_output_and_bibtex_error(self):
        self.built()
        (self.root / 'build/main/main.bbl').unlink()
        self.fails('Missing BibTeX', source_only=False)
        self.built()
        self.write('build/main/main.blg', 'Repeated entry---line 2\n')
        self.fails('BibTeX log:', source_only=False)

    def test_bibtex_error_summary_blocks_acceptance(self):
        self.built()
        self.write('build/main/main.blg', '(There were 2 error messages)\n')
        self.fails('BibTeX log:', source_only=False)

    def test_duplicate_float_argument_is_reported_not_automatically_fixed(self):
        text = r'\begin{table*}[!t] [t]\centering A table\end{table*}\cite{Known}'
        file = self.write('sections/intro.tex', text)
        result = self.check()
        self.assertFalse(result['errors'])
        self.assertTrue(any('duplicate float placement' in w for w in result['warnings']))
        self.assertEqual(file.read_text(), text)

    def test_failed_build_cannot_reuse_old_pdf(self):
        self.built()
        with patch.object(verify.subprocess, 'run', return_value=subprocess.CompletedProcess([], 2, 'old PDF exists', 'error')):
            self.fails('Report build failed', source_only=False, build=True)

    def test_build_success_requires_new_artifacts(self):
        with patch.object(verify.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, '', '')):
            self.fails('Missing compiled', source_only=False, build=True)

    def test_build_success_checks_generated_artifacts(self):
        def build(*args, **kwargs):
            self.built()
            return subprocess.CompletedProcess([], 0, 'built', '')
        with patch.object(verify.subprocess, 'run', side_effect=build):
            self.assertEqual(self.check(source_only=False, build=True)['errors'], [])


if __name__ == '__main__':
    unittest.main(verbosity=2)
