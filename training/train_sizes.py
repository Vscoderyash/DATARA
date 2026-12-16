"""Fetch, audit, and train DATARA's 100K, 500K, and 1M parameter models."""
import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request

import torch
import numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api.collection import fetch_bytes
from training.data import normalize_corpus
from training.small_models import DATARACompact, MODEL_CONFIGS, count_parameters

ARTIFACT_DIR = Path(os.getenv("DATARA_ARTIFACT_DIR", ROOT / "artifacts")).expanduser()
DATA_DIR = Path(os.getenv("DATARA_DATA_DIR", ARTIFACT_DIR / "data")).expanduser()
CORPUS_PATH = DATA_DIR / "brain_corpus.jsonl"
DATASET_MANIFEST_PATH = DATA_DIR / "dataset_manifest.json"
DEFAULT_STEPS = {"datara-100k": 1000, "datara-500k": 1400, "datara-1m": 1800}
BOS, EOS, PAD = "[BOS]", "[EOS]", "[PAD]"


def _now():
    return datetime.now(timezone.utc).isoformat()


def _sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _export_runtime_weights(model_dir):
    """Export the best PyTorch checkpoint to compact NumPy inference shards."""
    checkpoint_path = model_dir / "model.pt"
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    arrays = {name: tensor.detach().cpu().numpy().astype(np.float32, copy=False)
              for name, tensor in payload["state_dict"].items()}
    inference_path = model_dir / "weights.npz"
    np.savez_compressed(inference_path, **arrays)
    digest = _sha256_file(inference_path)
    for old_part in model_dir.glob("weights.npz.part-*"):
        old_part.unlink()
    chunk_size = 128 * 1024
    with inference_path.open("rb") as source:
        index = 0
        while True:
            chunk = source.read(chunk_size)
            if not chunk:
                break
            (model_dir / f"weights.npz.part-{index:03d}").write_bytes(chunk)
            index += 1
    inference_path.unlink()
    return digest


def _write_corpus(rows, stats, server_total=None, snapshot_at=None):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with CORPUS_PATH.open("w", encoding="utf-8") as handle:
        for item in rows:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    manifest = {
        "created_at": _now(),
        "server_record_count": server_total,
        "snapshot_at": snapshot_at,
        "records": len(rows),
        "source_counts": dict(sorted(Counter(row["source"] for row in rows).items())),
        "category_counts": dict(sorted(Counter(row["category"] or "Uncategorized" for row in rows).items())),
        "records_with_source_url": sum(1 for row in rows if row["source"] and row["url"]),
        "mean_text_characters": round(sum(len(row["text"]) for row in rows) / max(1, len(rows)), 1),
        "training_source_policy": "Only English Wikipedia records are used for model gradients because the pages provide CC BY-SA source attribution; other Brain records remain retrieval-only until their training terms are verified.",
        "attribution_records": [
            {"title": row["title"], "url": row["url"], "source": row["source"],
             "category": row.get("category", "")}
            for row in rows
        ],
        "corpus_sha256": _sha256_file(CORPUS_PATH),
        **stats,
    }
    DATASET_MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Clean corpus: {len(rows):,} records; removed {stats['duplicates']:,} duplicates and {stats['filtered_unusable']:,} unusable rows")
    return rows, manifest


def _training_eligible(raw_rows):
    """Restrict training to the source with a documented reusable text license."""
    rows = [
        row for row in raw_rows
        if str((row or {}).get("source", "")).strip().casefold() == "wikipedia"
        and str((row or {}).get("url", "")).strip().lower().startswith("https://en.wikipedia.org/wiki/")
    ]
    return rows, len(raw_rows) - len(rows)


def fetch_corpus(base_url):
    """Read a fixed, rowid-paginated snapshot from the public shared Brain."""
    api_key = os.getenv("DATARA_API_KEY", "")
    if not api_key.startswith("dtr_"):
        raise SystemExit("Create a DATARA API key and set DATARA_API_KEY in your local environment before fetching the Brain.")
    base_url = base_url.rstrip("/")
    cursor = ""
    cursor_end = ""
    snapshot_at = ""
    total = None
    raw_rows = []
    page_count = 0
    while True:
        params = {"limit": 200, "cursor": cursor, "source": "Wikipedia"}
        if cursor_end:
            params["cursor_end"] = cursor_end
        if snapshot_at:
            params["snapshot_at"] = snapshot_at
        url = f"{base_url}/api/brain/corpus?{urlencode(params)}"
        if page_count:
            time.sleep(1.05)
        request = Request(url, headers={"User-Agent": "DATARA-model-builder/1.0",
                                       "Authorization": "Bearer " + api_key})
        payload = json.loads(fetch_bytes(request, timeout=45, max_bytes=5_000_000).decode("utf-8"))
        page_count += 1
        total = payload.get("total", total)
        cursor_end = payload.get("cursor_end") or cursor_end
        snapshot_at = payload.get("snapshot_at") or snapshot_at
        batch = payload.get("items", [])
        raw_rows.extend(batch)
        next_cursor = payload.get("next_cursor")
        print(f"Fetched {len(raw_rows):,} / {total if total is not None else '?'} Brain records")
        if next_cursor is None or not batch:
            break
        if next_cursor == cursor:
            raise SystemExit("The corpus cursor did not advance; stopping to avoid an incomplete dataset.")
        cursor = str(next_cursor)
    eligible, excluded = _training_eligible(raw_rows)
    rows, stats = normalize_corpus(eligible)
    stats["excluded_not_license_verified"] = excluded
    if not rows:
        raise SystemExit("The Brain corpus contains no clean, attributed records.")
    return _write_corpus(rows, stats, server_total=total, snapshot_at=snapshot_at)[0]


def load_corpus():
    if not CORPUS_PATH.exists():
        raise SystemExit("Corpus file not found. Run with --fetch first.")
    previous_manifest = {}
    if DATASET_MANIFEST_PATH.exists():
        try:
            previous_manifest = json.loads(DATASET_MANIFEST_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            previous_manifest = {}
    with CORPUS_PATH.open(encoding="utf-8") as handle:
        raw_rows = [json.loads(line) for line in handle if line.strip()]
    eligible, excluded = _training_eligible(raw_rows)
    rows, stats = normalize_corpus(eligible)
    stats["excluded_not_license_verified"] = max(excluded, int(previous_manifest.get("excluded_not_license_verified", 0)))
    for key in ("received", "duplicates", "filtered_unusable"):
        if key in previous_manifest:
            stats[key] = previous_manifest[key]
    if len(rows) < 3:
        raise SystemExit("At least three clean records are required for train, validation, and test partitions.")
    return _write_corpus(
        rows, stats,
        server_total=previous_manifest.get("server_record_count"),
        snapshot_at=previous_manifest.get("snapshot_at"),
    )[0]


def _answer_text(row):
    text = row["text"].strip()
    sentences = text.split(". ")
    answer = ". ".join(sentences[:3]).strip()
    if answer and not answer.endswith((".", "!", "?")):
        answer += "."
    return answer[:700]


def _make_examples(rows):
    examples = []
    for row in rows:
        title = row["title"]
        category = row.get("category") or "general knowledge"
        evidence = row["text"][:750]
        question = f"What is {title}?"
        prefix = (
            "Use the DATARA Brain evidence to answer the user. If it does not support a detail, say so.\n"
            f"Category: {category}\nUser: {question}\n"
            f"DATARA Brain evidence: {title}. {evidence}\nAssistant: "
        )
        examples.append((prefix, "According to the DATARA Brain, " + _answer_text(row)))
    return examples


def build_tokenizer(texts, vocab_size, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=1,
        special_tokens=[PAD, BOS, EOS, "[UNK]"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tokenizer.train_from_iterator(texts, trainer=trainer)
    actual = tokenizer.get_vocab_size()
    if actual != vocab_size:
        raise SystemExit(f"Tokenizer produced {actual:,} IDs, but this model requires exactly {vocab_size:,}.")
    tokenizer.save(str(path))
    return tokenizer


def encode_examples(examples, tokenizer, max_seq_len):
    bos = tokenizer.token_to_id(BOS)
    eos = tokenizer.token_to_id(EOS)
    pad = tokenizer.token_to_id(PAD)
    result = []
    for prefix, answer in examples:
        prefix_ids = tokenizer.encode(prefix).ids
        answer_ids = tokenizer.encode(answer).ids[:max_seq_len // 2]
        if not answer_ids:
            continue
        available_prefix = max(1, max_seq_len - len(answer_ids) - 1)
        prefix_ids = prefix_ids[-available_prefix:]
        tokens = [bos, *prefix_ids, *answer_ids, eos]
        answer_start = 1 + len(prefix_ids)
        inputs = tokens[:-1]
        targets = tokens[1:]
        labels = [-100] * max(0, answer_start - 1) + targets[max(0, answer_start - 1):]
        labels = labels[:len(inputs)]
        result.append((torch.tensor(inputs, dtype=torch.long), torch.tensor(labels, dtype=torch.long)))
    if not result or not any((target != -100).any().item() for _, target in result):
        raise SystemExit("The tokenizer did not produce answer targets for training.")
    return result, pad


def get_batch(examples, batch_size, pad_id, device):
    selected = random.choices(examples, k=batch_size)
    length = max(len(x) for x, _ in selected)
    inputs, targets = [], []
    for x, y in selected:
        missing = length - len(x)
        inputs.append(torch.nn.functional.pad(x, (0, missing), value=pad_id))
        targets.append(torch.nn.functional.pad(y, (0, missing), value=-100))
    return torch.stack(inputs).to(device), torch.stack(targets).to(device)


@torch.no_grad()
def evaluate(model, examples, pad_id, device, batch_size=8, batches=16):
    model.eval()
    losses = []
    usable = [item for item in examples if (item[1] != -100).any().item()]
    for offset in range(0, min(len(usable), batch_size * batches), batch_size):
        batch = usable[offset:offset + batch_size]
        length = max(len(x) for x, _ in batch)
        xs = [torch.nn.functional.pad(x, (0, length - len(x)), value=pad_id) for x, _ in batch]
        ys = [torch.nn.functional.pad(y, (0, length - len(y)), value=-100) for _, y in batch]
        _, loss = model(torch.stack(xs).to(device), torch.stack(ys).to(device))
        if loss is not None and torch.isfinite(loss):
            losses.append(float(loss.item()))
    model.train()
    return sum(losses) / max(1, len(losses))


def train_one(model_name, train_rows, val_rows, steps, batch_size, seed):
    config = MODEL_CONFIGS[model_name]
    model_dir = PROJECT_ROOT / "models" / model_name
    model_dir.mkdir(parents=True, exist_ok=True)
    for pattern in ("model.pt.part-*", "weights.npz.part-*"):
        for stale_part in model_dir.glob(pattern):
            stale_part.unlink()
    texts = [prefix + answer for prefix, answer in train_rows]
    tokenizer = build_tokenizer(texts, config.vocab_size, model_dir / "tokenizer.json")
    train_data, pad_id = encode_examples(train_rows, tokenizer, config.max_seq_len)
    val_data, _ = encode_examples(val_rows, tokenizer, config.max_seq_len)
    train_tokens = sum(int((target != -100).sum().item()) for _, target in train_data)
    val_tokens = sum(int((target != -100).sum().item()) for _, target in val_data)
    if train_tokens < 20_000:
        raise SystemExit(f"Only {train_tokens:,} training answer tokens are available; at least 20,000 are required for this experiment.")

    random.seed(seed)
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = DATARACompact(config).to(device)
    parameters = count_parameters(model)
    if not (config.target_parameters <= parameters < config.target_parameters + 10_000):
        raise SystemExit(f"Unexpected {model_name} parameter count: {parameters:,}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.05)
    best_val = math.inf
    best_step = 0
    started = time.time()
    log_path = model_dir / "training.jsonl"
    log_path.write_text("", encoding="utf-8")
    for step in range(1, steps + 1):
        model.train()
        x, y = get_batch(train_data, batch_size, pad_id, device)
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        if loss is None or not torch.isfinite(loss):
            raise SystemExit(f"Training became unstable at step {step} for {model_name}.")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == steps:
            val_loss = evaluate(model, val_data, pad_id, device)
            print(f"{model_name} step {step}/{steps} · train loss {loss.item():.4f} · validation loss {val_loss:.4f}", flush=True)
            with log_path.open("a", encoding="utf-8") as log:
                log.write(json.dumps({
                    "event": "validation", "model": model_name, "step": step,
                    "steps_requested": steps, "training_loss": round(float(loss.item()), 6),
                    "validation_loss": round(val_loss, 6), "elapsed_seconds": round(time.time() - started, 1),
                }) + "\n")
            if val_loss < best_val:
                best_val = val_loss
                best_step = step
                torch.save({"state_dict": model.cpu().state_dict()}, model_dir / "model.pt")
                model.to(device)

    inference_sha256 = _export_runtime_weights(model_dir)
    dataset_manifest = json.loads(DATASET_MANIFEST_PATH.read_text(encoding="utf-8"))
    manifest = {
        "id": model_name,
        "created_at": _now(),
        "status": "trained",
        "parameter_count": parameters,
        "config": asdict(config),
        "training": {
            "steps_requested": steps,
            "best_step": best_step,
            "batch_size": batch_size,
            "training_records": len(train_rows),
            "validation_records": len(val_rows),
            "training_answer_tokens": train_tokens,
            "validation_answer_tokens": val_tokens,
            "best_validation_loss": round(best_val, 6),
            "elapsed_seconds": round(time.time() - started, 1),
            "device": device,
            "seed": seed,
        },
        "dataset": {
            "sha256": dataset_manifest.get("corpus_sha256"),
            "records": dataset_manifest.get("records"),
            "source_counts": dataset_manifest.get("source_counts"),
            "category_counts": dataset_manifest.get("category_counts"),
            "records_with_source_url": dataset_manifest.get("records_with_source_url"),
            "license_note": "The source directory retains page URLs and source names. Wikipedia text is CC BY-SA and should be attributed to the linked page.",
        },
    }
    (model_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    manifest["checkpoint_sha256"] = _sha256_file(model_dir / "model.pt")
    manifest["inference_sha256"] = inference_sha256
    (model_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with log_path.open("a", encoding="utf-8") as log:
        log.write(json.dumps({"event": "complete", "model": model_name,
                              "parameter_count": parameters, "best_step": best_step,
                              "best_validation_loss": round(best_val, 6),
                              "checkpoint_sha256": manifest["checkpoint_sha256"],
                              "inference_sha256": inference_sha256}) + "\n")
    (model_dir / "model.pt").unlink(missing_ok=True)
    print(f"Saved {model_name}: {parameters:,} trainable parameters; validation loss {best_val:.4f}; best step {best_step}", flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="fetch a fresh public DATARA Brain snapshot first")
    parser.add_argument("--base-url", default="https://datara-xi.vercel.app")
    parser.add_argument("--model", choices=["all", *MODEL_CONFIGS], default="all")
    parser.add_argument("--steps", type=int, default=0, help="override the default training-step count for each selected model")
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()
    if args.fetch:
        fetch_corpus(args.base_url)
    rows = load_corpus()
    shuffled = list(rows)
    random.Random(args.seed).shuffle(shuffled)
    train_end = max(1, min(len(shuffled) - 1, int(len(shuffled) * 0.9)))
    train_rows = _make_examples(shuffled[:train_end])
    val_rows = _make_examples(shuffled[train_end:])
    attribution_manifest = json.loads(DATASET_MANIFEST_PATH.read_text(encoding="utf-8"))
    attribution_path = PROJECT_ROOT / "models" / "ATTRIBUTION.md"
    attribution_path.parent.mkdir(parents=True, exist_ok=True)
    attribution_lines = [
        "# DATARA model-training source attribution",
        "",
        "These experimental model checkpoints were trained only on source-attributed English Wikipedia introductory text from the DATARA Brain.",
        "The linked pages provide the article-level attribution. English Wikipedia text is generally available under CC BY-SA 4.0, with exceptions identified by the individual page or its source material.",
        "",
        "- Terms of Use: https://foundation.wikimedia.org/wiki/Terms_of_Use",
        "- CC BY-SA 4.0: https://creativecommons.org/licenses/by-sa/4.0/",
        f"- Snapshot: {attribution_manifest.get('snapshot_at') or attribution_manifest.get('created_at')}",
        f"- Corpus SHA-256: `{attribution_manifest.get('corpus_sha256', '')}`",
        f"- Clean source records: {len(rows):,}",
        "",
        "## Attributed pages",
        "",
    ]
    attribution_lines.extend(
        f"- [{row['title']}]({row['url']}) — {row.get('category') or 'Uncategorized'}"
        for row in rows
    )
    attribution_path.write_text("\n".join(attribution_lines) + "\n", encoding="utf-8")
    selected = list(MODEL_CONFIGS) if args.model == "all" else [args.model]
    manifests = []
    for index, model_name in enumerate(selected):
        steps = args.steps or DEFAULT_STEPS[model_name]
        batch_size = {"datara-100k": 16, "datara-500k": 8, "datara-1m": 4}[model_name]
        manifests.append(train_one(model_name, train_rows, val_rows, steps, batch_size, args.seed + index))
    summary = {
        "created_at": _now(),
        "corpus_sha256": json.loads(DATASET_MANIFEST_PATH.read_text(encoding="utf-8")).get("corpus_sha256"),
        "models": [{"id": item["id"], "parameter_count": item["parameter_count"],
                    "validation_loss": item["training"]["best_validation_loss"]} for item in manifests],
    }
    (PROJECT_ROOT / "models" / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
