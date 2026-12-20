"""Train compact DATARA extractive readers on SQuAD 1.1."""
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
import math
import random
import time

import torch
from torch.nn import functional as F

from training import train_sizes as helpers
from training.small_models import MODEL_CONFIGS, count_parameters
from training.span_models import DATARASpanReader
from training.span_tokens import span_input
from training.qa_data import DATA, HASHES, ROOT

STAGE = ROOT / 'training/artifacts/span_stage'
STEPS = {'datara-100k': 1600, 'datara-500k': 2400, 'datara-1m': 3200}
BATCHES = {'datara-100k': 16, 'datara-500k': 8, 'datara-1m': 8}


def read_split(name, limit, seed):
    raw = (DATA / f'{name}.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != HASHES[name]:
        raise ValueError(f'{name} checksum mismatch')
    rows, seen = [], set()
    for article in json.loads(raw)['data']:
        for paragraph in article['paragraphs']:
            context = paragraph['context']
            for qa in paragraph['qas']:
                question = qa['question'].strip()
                key = ' '.join(question.casefold().split())
                if not key or key in seen or not qa['answers']:
                    continue
                answer = qa['answers'][0]
                start, text = answer['answer_start'], answer['text']
                if not text or context[start:start + len(text)] != text:
                    continue
                seen.add(key)
                rows.append((question, context, start, len(text), text))
    random.Random(seed).shuffle(rows)
    return rows[:limit]


def encode(rows, tokenizer):
    encoded = []
    for question, context, start, length, text in rows:
        item = span_input(tokenizer, question, context, start, length)
        if item and item[3] is not None:
            encoded.append((item[0], item[1], item[3], item[4], item[2], context, text))
    return encoded


def batch(items, pad):
    length = max(len(item[0]) for item in items)
    ids, masks, valid, starts, ends = [], [], [], [], []
    for tokens, context_start, start, end, *_ in items:
        ids.append(tokens + [pad] * (length - len(tokens)))
        masks.append([True] * len(tokens) + [False] * (length - len(tokens)))
        valid.append([context_start <= i < len(tokens) for i in range(length)])
        starts.append(start)
        ends.append(end)
    return (torch.tensor(ids), torch.tensor(masks), torch.tensor(valid),
            torch.tensor(starts), torch.tensor(ends))


def loss_for(model, data, pad):
    ids, mask, valid, starts, ends = batch(data, pad)
    a, b = model(ids, mask)
    a, b = a.masked_fill(~valid, -10000), b.masked_fill(~valid, -10000)
    return (F.cross_entropy(a, starts) + F.cross_entropy(b, ends)) / 2, a, b


def best_span(a, b, start, end, max_width=32):
    best = None
    for i in range(start, end):
        j = i + int(torch.argmax(b[i:min(end, i + max_width)]).item())
        score = float(a[i] + b[j])
        if best is None or score > best[0]:
            best = (score, i, j)
    return best


@torch.no_grad()
def evaluate(model, data, pad, batch_size):
    model.eval()
    losses, exact, f1, count = [], 0, 0.0, 0
    for offset in range(0, min(len(data), 256), batch_size):
        items = data[offset:offset + batch_size]
        loss, a, b = loss_for(model, items, pad)
        losses.append(float(loss))
        for row, item in enumerate(items):
            _, i, j = best_span(a[row], b[row], item[1], len(item[0]))
            left = item[4][i - item[1]][0]
            right = item[4][j - item[1]][1]
            prediction = item[5][left:right].casefold().split()
            reference = item[6].casefold().split()
            common = sum((Counter(prediction) & Counter(reference)).values())
            f1 += 2 * common / max(1, len(prediction) + len(reference))
            exact += int(prediction == reference)
            count += 1
    model.train()
    return sum(losses) / max(1, len(losses)), exact / max(1, count), f1 / max(1, count), count


def train(name, train_rows, dev_rows, steps, seed):
    config = MODEL_CONFIGS[name]
    directory = STAGE / 'models' / name
    directory.mkdir(parents=True, exist_ok=True)
    tokenizer = helpers.build_tokenizer((q + '\n' + c for q, c, *_ in train_rows),
                                        config.vocab_size, directory / 'tokenizer.json')
    train_data, dev_data = encode(train_rows, tokenizer), encode(dev_rows, tokenizer)
    if len(train_data) < 1000 or not dev_data:
        raise ValueError('Insufficient encoded QA data')
    pad = tokenizer.token_to_id('[PAD]')
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = DATARASpanReader(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.05)
    best, best_step, best_metrics = math.inf, 0, None
    started = time.time()
    log_path = directory / 'training.jsonl'
    with log_path.open('w', encoding='utf-8') as log:
        for step in range(1, steps + 1):
            rate = 5e-4 * min(1.0, step / 100) * (0.1 + 0.9 * (1 + math.cos(math.pi * step / steps)) / 2)
            for group in optimizer.param_groups:
                group['lr'] = rate
            items = rng.sample(train_data, min(BATCHES[name], len(train_data)))
            optimizer.zero_grad(set_to_none=True)
            loss, _, _ = loss_for(model, items, pad)
            if not torch.isfinite(loss):
                raise ValueError(f'Non-finite loss in {name} at {step}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if step == 1 or step % 200 == 0 or step == steps:
                val, exact, f1, n = evaluate(model, dev_data, pad, BATCHES[name])
                event = {'step': step, 'training_loss': float(loss.detach()), 'validation_loss': val,
                         'span_exact_match': exact, 'span_token_f1': f1, 'validation_samples': n,
                         'elapsed_seconds': round(time.time() - started, 1)}
                log.write(json.dumps(event) + '\n')
                log.flush()
                print(f'{name} {step}/{steps}: validation loss {val:.4f}, span F1 {f1:.3f}', flush=True)
                if val < best:
                    best, best_step, best_metrics = val, step, event
                    torch.save({'state_dict': model.state_dict()}, directory / 'model.pt')
    digest = helpers._export_runtime_weights(directory)
    (directory / 'model.pt').unlink()
    manifest = {'id': name, 'status': 'trained', 'architecture': 'extractive_qa',
                'parameter_count': count_parameters(model), 'config': asdict(config),
                'inference_sha256': digest, 'created_at': helpers._now(),
                'training': {'steps_requested': steps, 'best_step': best_step, 'batch_size': BATCHES[name],
                             'training_records': len(train_data), 'validation_records': len(dev_data),
                             'best_validation_loss': best, 'validation_metrics': best_metrics,
                             'elapsed_seconds': round(time.time() - started, 1), 'device': 'cpu', 'seed': seed},
                'dataset': {'source': 'Stanford SQuAD 1.1', 'source_url': 'https://rajpurkar.github.io/SQuAD-explorer/',
                            'license': 'CC BY-SA 4.0', 'source_sha256': HASHES,
                            'split': 'Official train and dev; deterministic samples',
                            'attribution': 'Article URLs in models/squad_qa.json.gz'}}
    (directory / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=['all', *MODEL_CONFIGS], default='all')
    parser.add_argument('--steps', type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(2)
    train_rows, dev_rows = read_split('train', 16000, 1337), read_split('dev', 1500, 7331)
    selected = list(MODEL_CONFIGS) if args.model == 'all' else [args.model]
    for index, name in enumerate(selected):
        train(name, train_rows, dev_rows, args.steps or STEPS[name], 1337 + index)


if __name__ == '__main__':
    main()
