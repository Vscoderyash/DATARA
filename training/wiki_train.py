"""Train the Phase 2 decoder on every clean article, then tune it for QA."""
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import sqlite3
from urllib.request import urlopen

import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from training.small_models import DATARACompact, ModelConfig, count_parameters
from training.span_models import DATARASpanReader

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = ROOT / "models/datara-1m/tokenizer.json"
CONFIG = ModelConfig("datara-phase2", 4333, 256, 12, 8, 256, 64, 10_650_000)


def save_checkpoint(path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(path, device):
    return torch.load(path, map_location=device, weights_only=True) if path.exists() else None


def windows(tokenizer, text):
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    bos, eos = tokenizer.token_to_id("[BOS]"), tokenizer.token_to_id("[EOS]")
    ids = ([bos] if bos is not None else []) + ids + ([eos] if eos is not None else [])
    for start in range(0, len(ids) - 1, CONFIG.max_seq_len):
        yield ids[start:start + CONFIG.max_seq_len + 1]


def lm_step(model, optimizer, sequences, pad, device, step):
    length = max(len(s) - 1 for s in sequences)
    inputs = [s[:-1] + [pad] * (length - len(s) + 1) for s in sequences]
    targets = [s[1:] + [-100] * (length - len(s) + 1) for s in sequences]
    x, y = torch.tensor(inputs, device=device), torch.tensor(targets, device=device)
    rate = 3e-4 * min(step / 200, math.sqrt(200 / step))
    for group in optimizer.param_groups:
        group["lr"] = rate
    optimizer.zero_grad(set_to_none=True)
    _, loss = model(x, y)
    if not torch.isfinite(loss):
        raise ValueError("Non-finite language model loss.")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()


def pretrain(folder, reporter, batch_size, tokenizer, device):
    path = folder / "pretrain.pt"
    torch.manual_seed(1337)
    model = DATARACompact(CONFIG).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.05)
    saved = load_checkpoint(path, device)
    last_id, step = 0, 0
    if saved:
        if saved["batch_size"] != batch_size:
            raise ValueError("Resume with the original batch size.")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        last_id, step = saved["last_id"], saved["step"]
        if saved["complete"]:
            reporter.steps = step
            return model, step
    pad = tokenizer.token_to_id("[PAD]") or 0
    batch = []
    next_checkpoint = (step // 1000 + 1) * 1000
    def flush():
        nonlocal step
        if batch:
            step += 1
            lm_step(model, optimizer, batch, pad, device, step)
            reporter.steps = step
            batch.clear()

    conn = sqlite3.connect(folder / "articles.sqlite")
    try:
        for article_id, text in conn.execute("SELECT id,text FROM articles WHERE id>? ORDER BY id", [last_id]):
            reporter.check()
            # A deterministic 1% of article IDs is reserved for validation.
            if article_id % 100 != 0:
                for sequence in windows(tokenizer, text):
                    batch.append(sequence)
                    if len(batch) == batch_size:
                        flush()
            last_id = article_id
            if step >= next_checkpoint:
                flush()
                save_checkpoint(path, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "last_id": last_id, "step": step, "batch_size": batch_size, "complete": False})
                print(f"Phase 2 pretraining: {step:,} steps, article {last_id:,}", flush=True)
                next_checkpoint = (step // 1000 + 1) * 1000
        flush()
        model.eval()
        losses = []
        with torch.no_grad():
            for (text,) in conn.execute("SELECT text FROM articles WHERE id % 100=0 ORDER BY id LIMIT 128"):
                sequence = next(windows(tokenizer, text), None)
                if sequence:
                    ids = torch.tensor([sequence], device=device)
                    _, loss = model(ids[:, :-1], ids[:, 1:])
                    losses.append(float(loss))
        model.train()
        save_checkpoint(path, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "last_id": last_id, "step": step, "batch_size": batch_size, "complete": True,
            "validation_loss": sum(losses) / len(losses) if losses else None})
    finally:
        conn.close()
    return model, step


def squad_files():
    from training.qa_data import DATA, HASHES
    DATA.mkdir(parents=True, exist_ok=True)
    for split in ("train", "dev"):
        path = DATA / (split + ".json")
        if not path.exists():
            url = f"https://rajpurkar.github.io/SQuAD-explorer/dataset/{split}-v1.1.json"
            with urlopen(url, timeout=120) as response:
                raw = response.read()
            if hashlib.sha256(raw).hexdigest() != HASHES[split]:
                raise ValueError(f"SQuAD {split} checksum mismatch.")
            path.write_bytes(raw)


def finetune(folder, reporter, batch_size, tokenizer, device, pretrained, pre_steps):
    from training.train_spans import read_split, encode, batch, best_span
    from collections import Counter
    squad_files()
    train_data = encode(read_split("train", 1_000_000, 1337), tokenizer)
    dev_data = encode(read_split("dev", 256, 7331), tokenizer)
    if not train_data or not dev_data:
        raise ValueError("No usable SQuAD examples.")
    random.Random(1337).shuffle(train_data)
    model = DATARASpanReader(CONFIG).to(device)
    weights = {k: v for k, v in pretrained.state_dict().items() if k != "task_bias"}
    model.load_state_dict(weights, strict=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.05)
    path = folder / "qa.pt"
    saved = load_checkpoint(path, device)
    offset = step = 0
    if saved:
        if saved["batch_size"] != batch_size:
            raise ValueError("Resume with the original batch size.")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        offset, step = saved["offset"], saved["step"]
        reporter.steps = pre_steps + step
    pad = tokenizer.token_to_id("[PAD]") or 0
    model.train()
    while offset < len(train_data):
        reporter.check()
        items = train_data[offset:offset + batch_size]
        ids, mask, valid, starts, ends = [v.to(device) for v in batch(items, pad)]
        optimizer.zero_grad(set_to_none=True)
        a, b = model(ids, mask)
        a, b = a.masked_fill(~valid, -10000), b.masked_fill(~valid, -10000)
        loss = (F.cross_entropy(a, starts) + F.cross_entropy(b, ends)) / 2
        if not torch.isfinite(loss):
            raise ValueError("Non-finite QA loss.")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        offset += len(items)
        step += 1
        reporter.steps = pre_steps + step
        if step % 500 == 0 or offset == len(train_data):
            save_checkpoint(path, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "offset": offset, "step": step, "batch_size": batch_size})
            print(f"Phase 2 QA: {offset:,}/{len(train_data):,} examples", flush=True)
    model.eval()
    losses, f1, count = [], 0.0, 0
    with torch.no_grad():
        for offset in range(0, len(dev_data), batch_size):
            items = dev_data[offset:offset + batch_size]
            ids, mask, valid, starts, ends = [v.to(device) for v in batch(items, pad)]
            a, b = model(ids, mask)
            a, b = a.masked_fill(~valid, -10000), b.masked_fill(~valid, -10000)
            losses.append(float((F.cross_entropy(a, starts) + F.cross_entropy(b, ends)) / 2))
            for row, item in enumerate(items):
                _, i, j = best_span(a[row].cpu(), b[row].cpu(), item[1], len(item[0]))
                left, right = item[4][i - item[1]][0], item[4][j - item[1]][1]
                predicted, reference = item[5][left:right].casefold().split(), item[6].casefold().split()
                common = sum((Counter(predicted) & Counter(reference)).values())
                f1 += 2 * common / max(1, len(predicted) + len(reference))
                count += 1
    return model, {"validation_loss": sum(losses) / len(losses), "span_token_f1": f1 / count,
                   "validation_samples": count, "qa_training_examples": len(train_data),
                   "qa_steps": step}


def train(folder, reporter, batch_size):
    stage = folder / "model"
    if (stage / "manifest.json").exists():
        return
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    pretrained, steps = pretrain(folder, reporter, batch_size, tokenizer, device)
    model, metrics = finetune(folder, reporter, batch_size, tokenizer, device, pretrained, steps)
    stage.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.cpu().state_dict()}, stage / "model.pt")
    from training.train_sizes import _export_runtime_weights
    digest = _export_runtime_weights(stage, chunk_size=4 * 1024 * 1024)
    shutil.copyfile(TOKENIZER, stage / "tokenizer.json")
    manifest = {"id": CONFIG.name, "status": "trained", "architecture": "extractive_qa",
        "parameter_count": count_parameters(model), "config": asdict(CONFIG),
        "created_at": datetime.now(timezone.utc).isoformat(), "inference_sha256": digest,
        "training": {**metrics, "pretraining_steps": steps, "device": str(device),
                     "pretraining": "One pass over cleaned English Wikipedia articles; 1% ID holdout"},
        "dataset": {"source": "English Wikipedia and SQuAD 1.1",
                    "source_url": "https://dumps.wikimedia.org/enwiki/latest/",
                    "license": "CC BY-SA; see source pages for attribution and terms",
                    "attribution": "../articles.sqlite contains article titles and URLs"}}
    (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (stage / "model.pt").unlink()
