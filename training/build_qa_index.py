"""Build the attributed SQuAD training-question retrieval index (no dev data)."""
import gzip
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import quote

from training.qa_data import DATA, HASHES, ROOT


def main():
    raw = (DATA / 'train.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != HASHES['train']:
        raise ValueError('SQuAD training checksum mismatch')
    rows, seen, titles = [], set(), []
    for article in json.loads(raw)['data']:
        title = article['title']
        url = 'https://en.wikipedia.org/wiki/' + quote(title, safe='()_-')
        if article['paragraphs']:
            lead = article['paragraphs'][0]['context'].strip()[:700]
            titles.append([title.replace('_', ' '), url, lead])
        for paragraph in article['paragraphs']:
            context = paragraph['context']
            for qa in paragraph['qas']:
                question = qa['question'].strip()
                key = ' '.join(question.casefold().split())
                if not key or key in seen or not qa['answers']:
                    continue
                answer = qa['answers'][0]['text'].strip()
                sentence = next((s for s in re.split(r'(?<=[.!?])\s+', context)
                                 if answer and answer in s and 25 <= len(s) <= 350), None)
                if sentence:
                    seen.add(key)
                    rows.append([question, title.replace('_', ' '), url, sentence])
    payload = json.dumps(rows, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    output = ROOT / 'models/squad_qa.json.gz'
    compressed = gzip.compress(payload, mtime=0)
    for old in output.parent.glob(output.name + '.part-*'):
        old.unlink()
    for index, offset in enumerate(range(0, len(compressed), 128 * 1024)):
        output.with_name(output.name + f'.part-{index:03d}').write_bytes(compressed[offset:offset + 128 * 1024])
    manifest = {'records': len(rows), 'source': 'Stanford SQuAD 1.1 training split',
                'source_url': 'https://rajpurkar.github.io/SQuAD-explorer/', 'license': 'CC BY-SA 4.0',
                'source_sha256': HASHES['train'], 'index_sha256': hashlib.sha256(compressed).hexdigest(),
                'changes': 'Deduplicated questions; extracted answer-containing sentences with Wikipedia attribution.'}
    (ROOT / 'models/squad_qa_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    (ROOT / 'models/squad_titles.json').write_text(json.dumps(titles, ensure_ascii=False, separators=(',', ':')) + '\n', encoding='utf-8')
    print(f'Built {len(rows):,} attributed question records ({len(compressed):,} bytes)')


if __name__ == '__main__':
    main()
