"""Fetch DATARA shared Brain data and train DATARA Tiny-1M locally.

Never put CRON_SECRET in source code or commit it. Set it in the shell environment.
"""
import argparse
import json
import os
import random
import time
from pathlib import Path
from urllib.request import Request, urlopen

import torch
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

from model import (
    DATARA10M, MODEL_NAME, VOCAB_SIZE, MAX_SEQ_LEN, D_MODEL, N_HEADS,
    N_LAYERS, MIN_PARAMETER_COUNT, count_parameters,
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CORPUS_PATH = DATA_DIR / "brain_corpus.jsonl"
TOKENIZER_PATH = ROOT / "tokenizer.json"
CHECKPOINT_PATH = ROOT / "datara-10m.pt"


def fetch_corpus(base_url):
    secret = os.getenv("CRON_SECRET", "")
    if not secret:
        raise SystemExit("Set CRON_SECRET in your local environment; do not paste it into chat.")
    base_url = base_url.rstrip("/")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    offset = 0
    total = None
    seen = set()
    rows = []
    while True:
        url = f"{base_url}/api/model/corpus?limit=200&offset={offset}"
        request = Request(url, headers={"Authorization": "Bearer " + secret})
        with urlopen(request, timeout=45) as response:
            payload = json.loads(response.read().decode("utf-8"))
        total = payload.get("total", total)
        batch = payload.get("items", [])
        for item in batch:
            identity = (item.get("title", "").strip().lower(), item.get("text", "").strip().lower())
            if identity in seen or not identity[0] or not identity[1]:
                continue
            seen.add(identity)
            rows.append(item)
        next_offset = payload.get("next_offset")
        print(f"Fetched {len(rows):,} unique records (server reports {total})")
        if next_offset is None or not batch:
            break
        offset = int(next_offset)
    with CORPUS_PATH.open("w", encoding="utf-8") as handle:
        for item in rows:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"Saved {len(rows):,} records to {CORPUS_PATH}")
    return rows


def load_corpus():
    if not CORPUS_PATH.exists():
        raise SystemExit("Corpus file not found. Run with --fetch first.")
    with CORPUS_PATH.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    texts = []
    for row in rows:
        text = " ".join([
            row.get("title", ""),
            row.get("category", ""),
            row.get("source", ""),
            " ".join(row.get("tags", [])),
            row.get("text", ""),
        ]).strip()
        if text:
            texts.append(text)
    if not texts:
        raise SystemExit("The DATARA corpus is empty.")
    return texts


def build_tokenizer(texts):
    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=1,
        special_tokens=["[PAD]", "[BOS]", "[EOS]", "[UNK]"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tokenizer.train_from_iterator(texts, trainer=trainer)
    actual = tokenizer.get_vocab_size()
    if actual != VOCAB_SIZE:
        raise SystemExit(
            f"Corpus produced a {actual:,}-token vocabulary, but the model requires "
            f"{VOCAB_SIZE:,}. Collect more varied text before training."
        )
    tokenizer.save(str(TOKENIZER_PATH))
    return tokenizer


def encode_corpus(texts, tokenizer):
    bos = tokenizer.token_to_id("[BOS]")
    eos = tokenizer.token_to_id("[EOS]")
    documents = []
    for text in texts:
        ids = [bos, *tokenizer.encode(text).ids, eos]
        if len(ids) > MAX_SEQ_LEN + 1:
            # Split long documents into consecutive windows; keep their order.
            documents.extend(
                ids[start:start + MAX_SEQ_LEN + 1]
                for start in range(0, len(ids) - 1, MAX_SEQ_LEN)
            )
        else:
            documents.append(ids)
    token_count = sum(map(len, documents))
    if token_count < 100_000:
        raise SystemExit(
            f"Only {token_count:,} training tokens are available. Target at least 100,000 "
            "tokens for a first experiment; substantially more is needed for useful quality."
        )
    return [torch.tensor(document, dtype=torch.long) for document in documents]


def get_batch(documents, batch_size, device):
    eligible = [document for document in documents if len(document) >= 2]
    if not eligible:
        raise ValueError("No tokenized documents contain a next-token target.")
    selected = random.choices(eligible, k=batch_size)
    inputs, targets = [], []
    for document in selected:
        start = random.randrange(len(document) - 1)
        end = min(start + MAX_SEQ_LEN, len(document) - 1)
        x = document[start:end]
        y = document[start + 1:end + 1]
        # Pad short samples and exclude padding from the loss.
        padding = MAX_SEQ_LEN - len(x)
        inputs.append(torch.nn.functional.pad(x, (0, padding), value=0))
        targets.append(torch.nn.functional.pad(y, (0, padding), value=-100))
    x = torch.stack(inputs)
    y = torch.stack(targets)
    return x.to(device), y.to(device)


def train(steps, batch_size, seed=1337):
    if steps < 1 or batch_size < 1:
        raise ValueError("steps and batch_size must both be positive")
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    texts = load_corpus()
    tokenizer = build_tokenizer(texts)
    tokens = encode_corpus(texts, tokenizer)
    split = int(len(tokens) * 0.95)
    train_tokens, val_tokens = tokens[:split], tokens[split:]
    if not train_tokens or not val_tokens:
        raise SystemExit("Not enough validation tokens; collect more data.")

    if torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    token_count = sum(document.numel() for document in tokens)
    print(f"Training {MODEL_NAME} on {device}; tokens={token_count:,}")

    model = DATARA10M().to(device)
    params = count_parameters(model)
    if params < MIN_PARAMETER_COUNT:
        raise SystemExit(f"Expected at least {MIN_PARAMETER_COUNT:,} parameters; got {params:,}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)
    best_val = float("inf")
    started = time.time()

    for step in range(1, steps + 1):
        model.train()
        x, y = get_batch(train_tokens, batch_size, device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % 100 == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                vx, vy = get_batch(val_tokens, min(batch_size, 4), device)
                _, val_loss = model(vx, vy)
            value = float(val_loss.item())
            print(
                f"step {step:>6}/{steps} | train {loss.item():.4f} | "
                f"validation {value:.4f} | elapsed {time.time()-started:.0f}s"
            )
            if value < best_val:
                best_val = value
                torch.save({
                    "model_name": MODEL_NAME,
                    "parameter_count": params,
                    "step": step,
                    "validation_loss": value,
                    "model_state_dict": model.state_dict(),
                    "config": {
                        "vocab_size": VOCAB_SIZE,
                        "d_model": D_MODEL,
                        "layers": N_LAYERS,
                        "heads": N_HEADS,
                        "max_seq_len": MAX_SEQ_LEN,
                    },
                }, CHECKPOINT_PATH)
    print(f"Best checkpoint: {CHECKPOINT_PATH} (validation loss {best_val:.4f})")


def main():
    parser = argparse.ArgumentParser(description="Train DATARA 10M locally")
    parser.add_argument("--fetch", action="store_true", help="Fetch shared Brain corpus first")
    parser.add_argument("--base-url", default=os.getenv("DATARA_API_URL", "https://datara-xi.vercel.app"))
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()
    if args.fetch:
        fetch_corpus(args.base_url)
    train(args.steps, args.batch_size, args.seed)


if __name__ == "__main__":
    main()

