"""Fetch DATARA shared Brain data and train DATARA 10M locally.

Never put CRON_SECRET in source code or commit it. Set it in the shell environment.
"""
import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request

import torch
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api.collection import fetch_bytes

try:
    from .data import normalize_corpus as _normalize_corpus
except ImportError:
    from data import normalize_corpus as _normalize_corpus

try:
    from .model import (
        DATARA10M, MODEL_NAME, VOCAB_SIZE, MAX_SEQ_LEN, D_MODEL, N_HEADS,
        N_LAYERS, MIN_PARAMETER_COUNT, count_parameters,
    )
except ImportError:
    from model import (
        DATARA10M, MODEL_NAME, VOCAB_SIZE, MAX_SEQ_LEN, D_MODEL, N_HEADS,
        N_LAYERS, MIN_PARAMETER_COUNT, count_parameters,
    )

ARTIFACT_DIR = Path(os.getenv("DATARA_ARTIFACT_DIR", ROOT / "artifacts")).expanduser()
DATA_DIR = Path(os.getenv("DATARA_DATA_DIR", ARTIFACT_DIR / "data")).expanduser()
CORPUS_PATH = DATA_DIR / "brain_corpus.jsonl"
TOKENIZER_PATH = ARTIFACT_DIR / "tokenizer.json"
CHECKPOINT_PATH = ARTIFACT_DIR / "datara-10m.pt"
DATASET_MANIFEST_PATH = DATA_DIR / "dataset_manifest.json"
RUN_MANIFEST_PATH = ARTIFACT_DIR / "run_manifest.json"
TRAINING_LOG_PATH = ARTIFACT_DIR / "training.jsonl"


def _now():
    return datetime.now(timezone.utc).isoformat()


def _sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_dataset_manifest(rows, stats, server_total=None, snapshot_at=None):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    source_counts = dict(sorted(Counter(row["source"] for row in rows).items()))
    url_hash = _sha256_file(CORPUS_PATH) if CORPUS_PATH.exists() else ""
    manifest = {
        "created_at": _now(),
        "server_record_count": server_total,
        "snapshot_at": snapshot_at,
        "records": len(rows),
        "records_with_source_url": sum(1 for row in rows if row["source"] and row["url"]),
        "source_counts": source_counts,
        "corpus_sha256": url_hash,
        **stats,
    }
    DATASET_MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def fetch_corpus(base_url):
    secret = os.getenv("CRON_SECRET", "")
    if not secret:
        raise SystemExit("Set CRON_SECRET in your local environment; do not paste it into chat.")
    base_url = base_url.rstrip("/")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cursor = ""
    cursor_end = ""
    snapshot_at = ""
    total = None
    raw_rows = []
    while True:
        params = {"limit": 200, "cursor": cursor}
        if cursor_end:
            params["cursor_end"] = cursor_end
        if snapshot_at:
            params["snapshot_at"] = snapshot_at
        url = f"{base_url.rstrip('/')}/api/model/corpus?{urlencode(params)}"
        request = Request(url, headers={"Authorization": "Bearer " + secret})
        payload = json.loads(fetch_bytes(request, timeout=45, max_bytes=5_000_000).decode("utf-8"))
        total = payload.get("total", total)
        cursor_end = payload.get("cursor_end") or cursor_end
        snapshot_at = payload.get("snapshot_at") or snapshot_at
        batch = payload.get("items", [])
        raw_rows.extend(batch)
        next_cursor = payload.get("next_cursor")
        print(f"Fetched {len(raw_rows):,} records (server reports {total})")
        if next_cursor is None or not batch:
            break
        if next_cursor == cursor:
            raise SystemExit("The corpus export cursor did not advance; stopping to avoid an incomplete dataset.")
        cursor = str(next_cursor)
    rows, stats = _normalize_corpus(raw_rows)
    with CORPUS_PATH.open("w", encoding="utf-8") as handle:
        for item in rows:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    _write_dataset_manifest(rows, stats, server_total=total, snapshot_at=snapshot_at)
    print(f"Saved {len(rows):,} records to {CORPUS_PATH}")
    return rows


def load_corpus():
    if not CORPUS_PATH.exists():
        raise SystemExit("Corpus file not found. Run with --fetch first.")
    with CORPUS_PATH.open(encoding="utf-8") as handle:
        raw_rows = [json.loads(line) for line in handle if line.strip()]
    rows, stats = _normalize_corpus(raw_rows)
    if not rows:
        raise SystemExit("The DATARA corpus is empty.")
    with CORPUS_PATH.open("w", encoding="utf-8") as handle:
        for item in rows:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    _write_dataset_manifest(rows, stats)
    return rows


def _training_text(row):
    return " ".join([
        row.get("title", ""), row.get("category", ""), row.get("source", ""),
        " ".join(row.get("tags", [])), row.get("text", ""),
    ]).strip()


def build_tokenizer(texts):
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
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
    rows = load_corpus()
    if len(rows) < 2:
        raise SystemExit("At least two source-attributed records are required for a training/validation split.")
    shuffled_rows = list(rows)
    random.Random(seed).shuffle(shuffled_rows)
    split = max(1, min(len(shuffled_rows) - 1, int(len(shuffled_rows) * 0.95)))
    train_rows, val_rows = shuffled_rows[:split], shuffled_rows[split:]
    train_texts = [_training_text(row) for row in train_rows]
    val_texts = [_training_text(row) for row in val_rows]
    tokenizer = build_tokenizer(train_texts)
    train_tokens = encode_corpus(train_texts, tokenizer)
    val_tokens = encode_corpus(val_texts, tokenizer)
    if not train_tokens or not val_tokens:
        raise SystemExit("Not enough validation tokens; collect more data.")
    train_token_count = sum(document.numel() for document in train_tokens)
    val_token_count = sum(document.numel() for document in val_tokens)
    token_count = train_token_count + val_token_count
    if train_token_count < 100_000:
        raise SystemExit(
            f"Only {train_token_count:,} training tokens are available. Target at least 100,000 "
            "tokens for a first experiment; substantially more is needed for useful quality."
        )

    if torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"Training {MODEL_NAME} on {device}; records={len(rows):,}; tokens={token_count:,}")

    model = DATARA10M().to(device)
    params = count_parameters(model)
    if params < MIN_PARAMETER_COUNT:
        raise SystemExit(f"Expected at least {MIN_PARAMETER_COUNT:,} parameters; got {params:,}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)
    best_val = float("inf")
    best_step = None
    best_train_loss = None
    started = time.time()
    run_started_at = _now()
    dataset_manifest = json.loads(DATASET_MANIFEST_PATH.read_text(encoding="utf-8"))
    dataset_manifest.update({
        "training_documents": len(train_rows),
        "validation_documents": len(val_rows),
        "training_tokens": train_token_count,
        "validation_tokens": val_token_count,
        "split_ratio": "95/5 by record",
        "split_seed": seed,
    })
    DATASET_MANIFEST_PATH.write_text(json.dumps(dataset_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    with TRAINING_LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"at":run_started_at,"event":"run_started","model":MODEL_NAME,
            "parameter_count":params,"records":len(rows),"training_tokens":train_token_count,
            "validation_tokens":val_token_count,"device":device,"seed":seed},ensure_ascii=False)+"\n")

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
            if not math.isfinite(value):
                raise RuntimeError(f"Validation loss became non-finite at step {step}.")
            print(
                f"step {step:>6}/{steps} | train {loss.item():.4f} | "
                f"validation {value:.4f} | elapsed {time.time()-started:.0f}s"
            )
            with TRAINING_LOG_PATH.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"at":_now(),"event":"validation","step":step,
                    "training_loss":float(loss.item()),"validation_loss":value,
                    "elapsed_seconds":round(time.time()-started,2)},ensure_ascii=False)+"\n")
            if value < best_val:
                best_val = value
                best_step = step
                best_train_loss = float(loss.item())
                torch.save({
                    "model_name": MODEL_NAME,
                    "parameter_count": params,
                    "step": step,
                    "training_loss": float(loss.item()),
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
    if best_step is None:
        raise RuntimeError("Training finished without a finite validation checkpoint.")
    checkpoint_hash = _sha256_file(CHECKPOINT_PATH)
    tokenizer_hash = _sha256_file(TOKENIZER_PATH)
    run_manifest = {
        "training_completed": True,
        "model_name": MODEL_NAME,
        "parameter_count": params,
        "requested_steps": steps,
        "best_checkpoint_step": best_step,
        "validation_loss": best_val,
        "training_loss_at_best": best_train_loss,
        "training_records": len(train_rows),
        "validation_records": len(val_rows),
        "training_tokens": train_token_count,
        "validation_tokens": val_token_count,
        "dataset_sha256": dataset_manifest.get("corpus_sha256"),
        "dataset_manifest": str(DATASET_MANIFEST_PATH),
        "source_counts": dataset_manifest.get("source_counts", {}),
        "checkpoint_sha256": checkpoint_hash,
        "tokenizer_sha256": tokenizer_hash,
        "started_at": run_started_at,
        "completed_at": _now(),
        "elapsed_seconds": round(time.time() - started, 2),
        "device": device,
        "seed": seed,
        "config": {"vocab_size": VOCAB_SIZE, "d_model": D_MODEL, "layers": N_LAYERS,
                   "heads": N_HEADS, "max_seq_len": MAX_SEQ_LEN},
    }
    RUN_MANIFEST_PATH.write_text(json.dumps(run_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with TRAINING_LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"at":run_manifest["completed_at"],"event":"run_completed",
            "checkpoint_sha256":checkpoint_hash,"validation_loss":best_val,
            "elapsed_seconds":run_manifest["elapsed_seconds"]},ensure_ascii=False)+"\n")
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

