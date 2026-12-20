"""Retrieve attributed answer sentences for closely matching SQuAD questions."""
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from functools import lru_cache
import gzip
import hashlib
import json
import math
from pathlib import Path
import re

from api.brain import expand_concepts, terms

INDEX = Path(__file__).resolve().parent.parent / 'models/squad_qa.json.gz'
TITLE_INDEX = INDEX.with_name('squad_titles.json')


@lru_cache(maxsize=1)
def _title_index():
    if not TITLE_INDEX.exists():
        return {}
    rows = json.loads(TITLE_INDEX.read_text(encoding='utf-8'))
    return {frozenset(expand_concepts(terms(title))[0]): (title, url, lead)
            for title, url, lead in rows if terms(title)}


@lru_cache(maxsize=1)
def _load_index():
    parts = sorted(INDEX.parent.glob(INDEX.name + '.part-*'))
    if not parts:
        return [], {}, {}
    compressed = b''.join(part.read_bytes() for part in parts)
    manifest = json.loads(INDEX.with_name('squad_qa_manifest.json').read_text(encoding='utf-8'))
    if hashlib.sha256(compressed).hexdigest() != manifest['index_sha256']:
        return [], {}, {}
    rows = json.loads(gzip.decompress(compressed))
    postings = defaultdict(list)
    sizes = []
    for index, (question, _, _, _) in enumerate(rows):
        words = terms(question)
        sizes.append(len(words))
        for word in words:
            postings[word].append(index)
    return rows, dict(postings), sizes


def _question_kind(text):
    match = re.search(r'\b(what year|what date|how many|how much|who|when|where|why|which|what|how)\b', text, re.I)
    if not match:
        return None
    kind = match.group(1).casefold()
    return {'what year': 'when', 'what date': 'when', 'how many': 'quantity', 'how much': 'quantity'}.get(kind, kind)


def match_question(query, original_question):
    """Return one strong question match, or None when evidence is uncertain."""
    words = terms(query)
    kind = _question_kind(original_question)
    if words and re.match(r'\s*(?:what (?:is|are)|who (?:is|was|were)|explain|define|tell me about)\b', original_question, re.I):
        title_match = _title_index().get(frozenset(expand_concepts(words)[0]))
        if title_match:
            title, url, lead = title_match
            return {'id': 'squad-title:' + title, 'title': title, 'summary': lead, 'url': url,
                    'source': 'Stanford SQuAD / Wikipedia', 'category': 'Reference',
                    'brain_score': 1.0, 'question_match': True}
    if len(words) < 2 or not kind:
        return None
    rows, postings, sizes = _load_index()
    hits = Counter()
    for word in words:
        for index in postings.get(word, ()):
            hits[index] += 1
    best = None
    best_score = 0.0
    for index, overlap in hits.items():
        if _question_kind(rows[index][0]) != kind:
            continue
        coverage = overlap / len(words)
        similarity = 2 * overlap / max(1, len(words) + sizes[index])
        if overlap < 2 or coverage < 0.9 or similarity < 0.9:
            continue
        candidate_words = terms(rows[index][0])
        query_order = [w for w in re.findall(r'[a-z0-9]+', query.casefold()) if w in words]
        candidate_order = [w for w in re.findall(r'[a-z0-9]+', rows[index][0].casefold()) if w in candidate_words]
        if SequenceMatcher(None, query_order, candidate_order).ratio() < 0.75:
            continue
        # Favor rare shared terms when two questions have similar overlap.
        shared = words & candidate_words
        specificity = sum(math.log1p(len(rows) / len(postings[w])) for w in shared)
        score = similarity + min(specificity / 1000, 0.03)
        if score > best_score:
            best, best_score = index, score
    if best is None:
        return None
    _, title, url, sentence = rows[best]
    return {'id': 'squad:' + str(best), 'title': title, 'summary': sentence,
            'url': url, 'source': 'Stanford SQuAD / Wikipedia', 'category': 'Reference',
            'brain_score': best_score, 'question_match': True}
