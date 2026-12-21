import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pymupdf
from topic_experiments import coherence, diversity, load_corpus, preprocess, run_experiments


class TopicExperimentsTests(unittest.TestCase):
    def test_coherence_identical_occurrence(self):
        self.assertAlmostEqual(coherence([['а', 'б']], [['а', 'б'], ['в']])[0], 1.0)

    def test_coherence_absent_word(self):
        with self.assertRaises(ValueError):
            coherence([['а', 'б']], [['а']])

    def test_diversity(self):
        self.assertEqual(diversity([['а', 'б'], ['б', 'в']]), 0.75)

    def test_russian_lemmas(self):
        self.assertEqual(preprocess('Новыми документами правительства.'), ['новый', 'документ', 'правительство'])

    def test_publications_and_all_six_experiments(self):
        words = ('школа университет студент учитель пособие лекарство больница врач '
                 'дорога мост транспорт автобус завод предприятие рабочий производство '
                 'лес река природный животное').split()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            records = []
            font = pymupdf.Font('cjk')
            for index in range(20):
                attachments = []
                for part in range(2):
                    name = f'{index}-{part}.pdf'
                    with pymupdf.open() as pdf:
                        page = pdf.new_page()
                        page.insert_font(fontname='russian', fontbuffer=font.buffer)
                        terms = [words[(index + part * 4 + offset) % len(words)]
                                 for offset in range(4)]
                        page.insert_text((40, 80), ' '.join(terms), fontname='russian')
                        pdf.save(root / name)
                    attachments.append(name)
                records.append({'article_id': str(index), 'status': 'downloaded', 'pdf_files': attachments})
            records.append({'article_id': 'missing', 'status': 'no_pdf', 'pdf_files': []})
            manifest = root / 'manifest.jsonl'
            manifest.write_text('\n'.join(map(json.dumps, records)), encoding='utf-8')
            corpus, excluded = load_corpus(manifest)
            self.assertEqual(len(corpus), 20)
            self.assertEqual(excluded, [])
            self.assertIn('школа', corpus[0]['tokens'])
            self.assertIn('пособие', corpus[0]['tokens'])
            results = run_experiments(corpus)
            self.assertEqual([(r['model'], r['topic_count']) for r in results],
                             [(model, n) for model in ('LDA', 'NMF') for n in (5, 10, 15)])
            for result in results:
                self.assertEqual(len(result['topics']), result['topic_count'])
                self.assertTrue(-1 <= result['coherence_cv'] <= 1)
                self.assertTrue(0 < result['diversity'] <= 1)
            self.assertEqual(results, run_experiments(corpus))


if __name__ == '__main__':
    unittest.main()
