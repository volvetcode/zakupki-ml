"""Reproducible Russian government publication topic modeling experiments."""

import argparse
import json
import inspect
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pymupdf
from natasha import Doc, MorphVocab, NewsEmbedding, NewsMorphTagger, Segmenter
from scipy.sparse import csr_matrix
from sklearn.decomposition import LatentDirichletAllocation, NMF
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer

SEED = 42
TOPIC_COUNTS = (5, 10, 15)
TOP_WORDS = 10
WINDOW_SIZE = 110
RUSSIAN_WORD = re.compile(r'[а-яё]{3,}', re.IGNORECASE)
CONTENT_POS = {'NOUN', 'PROPN', 'ADJ', 'VERB', 'ADV'}


@lru_cache(maxsize=1)
def language_tools():
    # Natasha 1.6 uses a legacy introspection API removed in Python 3.11.
    with patch.object(inspect, "getargspec", lambda func: inspect.getfullargspec(func)[:4], create=True):
        vocab = MorphVocab()
    return Segmenter(), NewsMorphTagger(NewsEmbedding()), vocab


def preprocess(text):
    segmenter, tagger, vocab = language_tools()
    document = Doc(text)
    document.segment(segmenter)
    if not document.tokens:
        return []
    document.tag_morph(tagger)
    tokens = []
    for token in document.tokens:
        if token.pos in CONTENT_POS and RUSSIAN_WORD.fullmatch(token.text):
            token.lemmatize(vocab)
            if RUSSIAN_WORD.fullmatch(token.lemma):
                tokens.append(token.lemma.lower())
    return tokens


def load_corpus(manifest, *, ocr=True):
    corpus = []
    excluded = []
    with manifest.open(encoding='utf-8') as stream:
        for line in stream:
            record = json.loads(line)
            if record['status'] != 'downloaded':
                continue
            tokens = []
            empty_attachments = []
            for filename in record['pdf_files']:
                attachment_tokens = []
                with pymupdf.open(manifest.parent / filename) as pdf:
                    for page in pdf:
                        text = page.get_text(sort=True)
                        if ocr and not RUSSIAN_WORD.search(text) and page.get_images():
                            textpage = page.get_textpage_ocr(language="rus", dpi=200, full=True)
                            text = page.get_text(textpage=textpage, sort=True)
                        attachment_tokens.extend(preprocess(text))
                if not attachment_tokens:
                    empty_attachments.append(filename)
                tokens.extend(attachment_tokens)
            if (len(corpus) + len(excluded) + 1) % 25 == 0:
                print(f"Processed {len(corpus) + len(excluded) + 1} publications", flush=True)
            if tokens:
                corpus.append({'article_id': record['article_id'], 'tokens': tokens,
                               'empty_attachments': empty_attachments})
            else:
                excluded.append(record['article_id'])
    return corpus, excluded


def diversity(topics):
    return len(set(word for topic in topics for word in topic)) / sum(map(len, topics))


def coherence(topics, documents, window_size=WINDOW_SIZE):
    """C_v with boolean sliding windows, NPMI and indirect cosine similarity."""
    vocabulary = {word: index for index, word in enumerate(sorted(set().union(*topics)))}
    occurrence = np.zeros(len(vocabulary), dtype=np.int64)
    cooccurrence = np.zeros((len(vocabulary), len(vocabulary)), dtype=np.int64)
    total = 0
    for document in documents:
        if not document:
            continue
        ids = [vocabulary.get(word, -1) for word in document]
        active = Counter(ids[:window_size])
        rows, columns = [], []
        windows = max(1, len(ids) - window_size + 1)
        for start in range(windows):
            for word in active:
                if word >= 0:
                    rows.append(start)
                    columns.append(word)
            if start + window_size < len(ids):
                outgoing = ids[start]
                active[outgoing] -= 1
                if not active[outgoing]:
                    del active[outgoing]
                active[ids[start + window_size]] += 1
        matrix = csr_matrix((np.ones(len(rows), dtype=np.int64), (rows, columns)),
                            shape=(windows, len(vocabulary)))
        occurrence += np.asarray(matrix.sum(axis=0)).ravel()
        cooccurrence += (matrix.T @ matrix).toarray()
        total += windows
    if total == 0:
        raise ValueError('Coherence requires a nonempty corpus')
    if np.any(occurrence == 0):
        raise ValueError("Every topic term must occur in the corpus")
    probabilities = occurrence / total
    joint = cooccurrence / total
    epsilon = 1e-12
    with np.errstate(divide='ignore', invalid='ignore'):
        npmi = np.log((joint + epsilon) / np.outer(probabilities, probabilities)) / -np.log(joint + epsilon)
    npmi[joint == 1] = 1.0
    np.fill_diagonal(npmi, 1.0)
    scores = []
    for topic in topics:
        indices = [vocabulary[word] for word in topic]
        vectors = npmi[np.ix_(indices, indices)]
        context = vectors.sum(axis=0)
        norms = np.linalg.norm(vectors, axis=1) * np.linalg.norm(context)
        similarities = np.divide(vectors @ context, norms, out=np.zeros(len(indices)), where=norms > 0)
        scores.append(float(similarities.mean()))
    return scores


def run_experiments(corpus):
    documents = [record['tokens'] for record in corpus]
    vectorizer = CountVectorizer(analyzer=lambda tokens: tokens, min_df=2, max_df=0.95)
    counts = vectorizer.fit_transform(documents)
    tfidf = TfidfTransformer().fit_transform(counts)
    words = vectorizer.get_feature_names_out()
    if min(counts.shape) < max(TOPIC_COUNTS):
        raise ValueError('Corpus needs at least 15 publications and 15 retained terms')
    results = []
    for name, features in [('LDA', counts), ('NMF', tfidf)]:
        for number in TOPIC_COUNTS:
            print(f'Training {name}, {number} topics', flush=True)
            if name == 'LDA':
                model = LatentDirichletAllocation(n_components=number, random_state=SEED, max_iter=30)
            else:
                model = NMF(n_components=number, random_state=SEED, init='nndsvda', max_iter=1000)
            model.fit(features)
            topics = [words[np.argsort(-weights, kind='stable')[:TOP_WORDS]].tolist()
                      for weights in model.components_]
            results.append({'model': name, 'topic_count': number, 'topics': topics,
                            'diversity': diversity(topics), 'iterations': int(model.n_iter_)})
    all_topics = [topic for result in results for topic in result['topics']]
    scores = iter(coherence(all_topics, documents))
    for result in results:
        result['topic_coherence'] = [next(scores) for _ in result['topics']]
        result['coherence_cv'] = float(np.mean(result['topic_coherence']))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=Path('data/government_docs/manifest.jsonl'))
    parser.add_argument('--output', type=Path, default=Path('results/topic_experiments.json'))
    parser.add_argument('--no-ocr', action='store_true', help='Skip OCR for image-only pages')
    args = parser.parse_args()
    corpus, excluded = load_corpus(args.manifest, ocr=not args.no_ocr)
    print(f'Usable publications: {len(corpus)}; empty publications: {len(excluded)}', flush=True)
    results = run_experiments(corpus)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {'seed': SEED, 'publication_count': len(corpus), 'excluded_publications': excluded,
              'empty_attachments': [name for record in corpus for name in record['empty_attachments']],
              'window_size': WINDOW_SIZE, 'top_words': TOP_WORDS, 'ocr_enabled': not args.no_ocr,
              'experiments': results}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    for result in results:
        print(f"{result['model']:3} {result['topic_count']:2}: C_v={result['coherence_cv']:.4f}, diversity={result['diversity']:.4f}")


if __name__ == '__main__':
    main()
